//! `ReservedSmem` (`[262,117..262,144)`), `ContinuationDescriptor` encoder, and
//! `continuation_bootloader_program_*` physical launch engine (`REAL_1_TODO_PLAN.md` §8.1).

use crate::error::{LibTpuError, LibTpuResult};
use crate::hal::chip_config::{
    canonical_chip_config_archive_name, load_chip_config_by_archive_name,
    load_continuation_bootloader_for_generation,
};
use crate::hal::physical_chip_dma::{PhysicalChipDmaSession, PhysicalChipQueueDriver};
use crate::hal::physical_dispatcher::decode_memory_segment_payload;
use crate::hal::pxc_uhi_driver::PxcCoreId;
use crate::hal::vf_firmware_queue::{FwRunControlAction, FwSyncFlagOp};
use crate::proto::generated_prost_schemas::tpu::tpu_memory_segment_proto;
use crate::proto::{TpuChipConfigProto, TpuCoreProgramProto, TpuSegmentTypeProto};
use crate::types::{DeepseaFwCoreType, DeviceId, PhysicalHbmAddr, TpuGeneration};

/// Total `32`-bit words in `TensorCore` `SMEM` across `v4`–`v7x` (`262,144` words = `1 MiB`).
pub const TENSORCORE_SMEM_TOTAL_WORDS: u32 = 262_144;

/// End word offset (exclusive) of `USER` `SMEM` (`262,117` = `0x3FFE5`).
pub const TENSORCORE_SMEM_USER_END_WORD: u32 = 262_117;

/// Number of `32`-bit words in `ReservedSmem` (`262,144 - 262,117 = 27` words = `108` B).
pub const RESERVED_SMEM_WORDS: usize = 27;

/// `SMEM` word offset of top `USER`/profiler sentinel word (`262,116`; holds `0xC0C0C0C0` under `TpuMemoryReservationType = 49` @ `0x11d9ed68`).
pub const FIRST_PARAMETER_SMEM_WORD: u32 = 262_116;

/// Hardware sentinel written to `SMEM[262,116]` (`TpuMemoryReservationType = 49` @ `0x11d9ed68`) above the `8` XLA `UserReservedTopSmemBlocks`.
pub const XLA_TOP_SMEM_PROFILER_SENTINEL: u32 = 0xC0C0_C0C0;

/// `SMEM` word offset of `kBlocks[0]` (`root_output_or_temp_slab`, `262,115`) under the XLA `SmemAbi` calling convention.
pub const XLA_ROOT_OUTPUT_OR_TEMP_SMEM_WORD: u32 = 262_115;

/// Number of `32`-bit `SMEM` words reserved by `xla::jellyfish::SmemAbi::GetUserReservedTopSmemBlocks`
/// (`[262,108..=262,115]`, `8` words below the `SMEM[262,116]` sentinel).
pub const XLA_USER_RESERVED_TOP_SMEM_WORDS: usize = 8;

/// `SMEM` word offset of input parameter `0` (`262,107`) under the XLA `SmemAbi` calling convention.
///
/// `[inputs..., extra_outputs...]` sit at `SMEM[262,107 - slot_idx]`, while `outputs[0]` sits in `kBlocks[0]` at `SMEM[262,115]`.
pub const FIRST_XLA_BUFFER_SMEM_WORD: u32 = 262_107;

/// Builds the `8`-word `XlaRuntimeUtil::CreateRunConfig` (`0x11988b20`) top-`USER`-`SMEM` block array.
///
/// Populates `SMEM[262115]` down to `SMEM[262108]` (immediately below `SMEM[262116] = 0xC0C0_C0C0`) with
/// `[temp_or_root_output_word_offset, replica_id, partition_id, core_id, launch_id, cmem_const_word_offset_or_ffffffff, packed_chip_coords, 0]`.
///
/// # Arguments
///
/// * `replica_id` - Logical XLA replica ID (`0` on single-replica runs).
/// * `partition_id` - Logical XLA partition ID (`0` on single-partition runs).
/// * `core_id` - Logical core ordinal (`0` or `1`).
/// * `launch_id` - Per-launch sequence ID (`0` when ungrouped).
/// * `temp_hbm_word_offset` - Optional scratch temporary buffer HBM word offset (`0` if none).
/// * `cmem_const_word_offset` - Optional constant table HBM/CMEM word offset (`None` -> `0xFFFF_FFFF`).
/// * `packed_chip_coords` - Packed 3D chip coordinates `(z << 20) | (y << 10) | x`.
#[must_use]
pub const fn default_xla_user_reserved_top_smem_blocks(
    replica_id: u32,
    partition_id: u32,
    core_id: u32,
    launch_id: u32,
    temp_hbm_word_offset: u32,
    cmem_const_word_offset: Option<u32>,
    packed_chip_coords: u32,
) -> [u32; XLA_USER_RESERVED_TOP_SMEM_WORDS] {
    let const_word = match cmem_const_word_offset {
        Some(w) => w,
        None => 0xFFFF_FFFF,
    };
    [
        temp_hbm_word_offset,
        replica_id,
        partition_id,
        core_id,
        launch_id,
        const_word,
        packed_chip_coords,
        0,
    ]
}

/// System low `SMEM` word `0`: `CHIP_ID`.
pub const SMEM_WORD_CHIP_ID: u32 = 0;
/// System low `SMEM` word `1`: `CORE_INDEX`.
pub const SMEM_WORD_CORE_INDEX: u32 = 1;
/// System low `SMEM` word `2`: `PHYSICAL_CHIP_BOUNDS`.
pub const SMEM_WORD_PHYSICAL_CHIP_BOUNDS: u32 = 2;
/// System low `SMEM` word `13` (`0x0D`): `HOST_COMMAND_IOVA_BASE` (`4 KiB` PFN `iova >> 12`, `InitializeReservedSmem` @ `0x11a0ea48`).
pub const SMEM_WORD_HOST_COMMAND_IOVA_BASE: u32 = 13;
/// System low `SMEM` word `14` (`0x0E`): `HOST_COMMAND_PRODUCER_HOST_SYNC_FLAG_NUMBER` (`InitializeReservedSmem` @ `0x11a0ea82`).
pub const SMEM_WORD_HOST_COMMAND_PRODUCER_HOST_SYNC_FLAG_NUMBER: u32 = 14;
/// System low `SMEM` word `15` (`0x0F`): `HOST_COMMAND_CACHED_PRODUCER_OFFSET` (`InitializeReservedSmem` @ `0x11a0ea92`).
pub const SMEM_WORD_HOST_COMMAND_CACHED_PRODUCER_OFFSET: u32 = 15;

/// `ReservedSmem` word `262,117`: `TENSOR_CORE_STACK_SIZE`.
pub const SMEM_WORD_TENSOR_CORE_STACK_SIZE: u32 = 262_117;
/// `ReservedSmem` word `262,120`: `PROGRAM_ENTRY_POINT_SIZE` (in HBM granules).
pub const SMEM_WORD_PROGRAM_ENTRY_POINT_SIZE: u32 = 262_120;
/// `ReservedSmem` word `262,121`: `PROGRAM_ENTRY_POINT_ADDRESS` (in `4`-byte HBM words).
pub const SMEM_WORD_PROGRAM_ENTRY_POINT_ADDRESS: u32 = 262_121;
/// `ReservedSmem` word `262,122`: `PROGRAM_DESCRIPTOR_STATE` (`1 = runnable, 0 = terminator, 2 = skipped`).
pub const SMEM_WORD_PROGRAM_DESCRIPTOR_STATE: u32 = 262_122;
/// `ReservedSmem` word `262,123`: `PROGRAM_DESCRIPTOR_SIZE` (in HBM granules).
pub const SMEM_WORD_PROGRAM_DESCRIPTOR_SIZE: u32 = 262_123;
/// `ReservedSmem` word `262,132`: `LAUNCH_BARRIER_ID`.
pub const SMEM_WORD_LAUNCH_BARRIER_ID: u32 = 262_132;
/// `ReservedSmem` word `262,133`: `SAME_AS_LAST_PROGRAM`.
pub const SMEM_WORD_SAME_AS_LAST_PROGRAM: u32 = 262_133;
/// `ReservedSmem` word `262,134`: `CMEM_STACK_OFFSET`.
pub const SMEM_WORD_CMEM_STACK_OFFSET: u32 = 262_134;
/// `ReservedSmem` word `262,135`: `HBM_STACK_OFFSET` (`4`-byte HBM word offset).
pub const SMEM_WORD_HBM_STACK_OFFSET: u32 = 262_135;
/// `ReservedSmem` word `262,136`: `CMEM_OFFSET` (`4`-byte HBM/CMEM word offset).
pub const SMEM_WORD_CMEM_OFFSET: u32 = 262_136;
/// `ReservedSmem` word `262,137`: `HBM_OFFSET` (`4`-byte HBM base word offset).
pub const SMEM_WORD_HBM_OFFSET: u32 = 262_137;
/// `ReservedSmem` word `262,138`: `RUN_ID_LOW` (`30`-bit completion sequence tag).
pub const SMEM_WORD_RUN_ID_LOW: u32 = 262_138;
/// `ReservedSmem` word `262,139`: `RUN_ID_HIGH`.
pub const SMEM_WORD_RUN_ID_HIGH: u32 = 262_139;
/// `ReservedSmem` word `262,140`: `OVERLAY_ADDRESS`.
pub const SMEM_WORD_OVERLAY_ADDRESS: u32 = 262_140;
/// `ReservedSmem` words `262,141..=262,143`: `XPROF_PROGRAM_ID` (`3` words).
pub const SMEM_WORD_XPROF_PROGRAM_ID: u32 = 262_141;

/// Minimum `ContinuationDescriptor` DMA transfer alignment in bytes (`512` B).
pub const MIN_CONTINUATION_DESCRIPTOR_BYTES: usize = 512;

/// Returns the generation's maximum non-overlapping `PROGRAM_ENTRY_POINT_SIZE` window in bytes
/// (`TpuCoreProgramProto.entry_point.size` @ `0x119f49dc` & `ContinuationEnvelope` overlay threshold).
///
/// Prevents `continuation_bootloader`'s `HBM -> IMEM[0]` entry-point DMA (`PC = 372` on `v5e`,
/// `PC = 435` on `v6e`) from overwriting the running `continuation_bootloader` in upper `IMEM`;
/// kernels larger than this window overlay their remaining chunks via `ContinuationEnvelope` prologue
/// using `SMEM[262,137]` (`HBM_OFFSET`).
///
/// # Arguments
///
/// * `generation` - Target [`TpuGeneration`].
#[must_use]
pub const fn max_entry_point_bytes_for_generation(generation: TpuGeneration) -> usize {
    match generation {
        TpuGeneration::V4 | TpuGeneration::V4Lite => 14 * 512,
        TpuGeneration::V5e => 32 * 512,
        TpuGeneration::V5p => 38 * 512,
        TpuGeneration::V6e | TpuGeneration::V7x => 40 * 512,
        TpuGeneration::V2 | TpuGeneration::V3 => 16 * 512,
    }
}

/// Input parameters used to build a padded `ContinuationDescriptor` for `ContinuationQueue`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ContinuationDescriptorRequest<'a> {
    /// Physical HBM byte address of the target kernel's `IMEM` (`CODE`) segment (`hbm_bytes_per_word`-aligned).
    pub program_imem_hbm_addr: u64,
    /// Byte length of the kernel's `IMEM` (`CODE`) segment.
    pub program_imem_bytes: usize,
    /// Maximum non-overlapping entry-point byte window (`0` leaves `program_imem_bytes` unclamped).
    pub max_entry_point_bytes: usize,
    /// Physical HBM byte address of the kernel's `CMEM` (`DATA`) segment (`0` if none).
    pub cmem_hbm_addr: u64,
    /// Physical HBM byte address of the core's scratch stack (`HBM_STACK_OFFSET`).
    pub hbm_stack_addr: u64,
    /// Ordered kernel buffer physical HBM byte addresses (`[outputs[0], inputs..., outputs[1..]]`).
    ///
    /// When `xla_top_smem_header.is_some()`, `parameter_hbm_addrs[0]` populates `SMEM[262115]` if `hdr[0] == 0`
    /// and `parameter_hbm_addrs[1..]` map to `SMEM[262107 - idx]`; when `None`, all entries map to `SMEM[262116 - idx]`.
    pub parameter_hbm_addrs: &'a [u64],
    /// Monotonic `64`-bit run identifier (`low 30 bits` compared against `completion_state_sync_flag`).
    pub run_id: u64,
    /// `64`-bit program fingerprint recorded in `XPROF_PROGRAM_ID` (`0xE4/0xE8/0xEC` tagged `21`-bit triples).
    pub program_fingerprint: u64,
    /// Descriptor state (`1 = runnable`, `0 = terminator`, `2 = skipped`).
    pub descriptor_state: u32,
    /// Whether this dispatch reuses the exact same `IMEM` entry point as the previous launch.
    pub same_as_last_program: bool,
    /// Hardware HBM word size in bytes from `TpuChipPartsProto` (`512` on `v4`/`v5e`, `32` on `v5p`/`v6e`/`v7x`).
    pub hbm_bytes_per_word: u64,
    /// Hardware DMA granule size in bytes from `TpuChipPartsProto` (`512` on `v4`/`v5e`, `32` on `v5p`/`v6e`/`v7x`).
    pub dma_granule_bytes: usize,
    /// Optional `8`-word XLA `SmemAbi::GetUserReservedTopSmemBlocks` header placed at `SMEM[262115..=262108]` below `SMEM[262116] = 0xC0C0_C0C0`.
    pub xla_top_smem_header: Option<[u32; XLA_USER_RESERVED_TOP_SMEM_WORDS]>,
}

/// Encoded, granule-aligned `ContinuationDescriptor` ready for HBM continuation-ring DMA.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EncodedContinuationDescriptor {
    /// Padded little-endian `ContinuationDescriptor` payload (`len % max(512, dma_granule_bytes) == 0`).
    pub bytes: Vec<u8>,
    /// Exact destination byte offset in `1 MiB` `TensorCore` `SMEM` (`1_048_576 - bytes.len()`).
    pub smem_destination_byte_offset: u64,
    /// Descriptor size in hardware DMA granules (`PROGRAM_DESCRIPTOR_SIZE = bytes.len() / dma_granule_bytes`).
    pub descriptor_granules: u32,
}

/// Encodes a [`ContinuationDescriptorRequest`] matching `ReservedSmemFiller::FillCoreBuffer`
/// (`0x11d9e7c0`), `XlaRuntimeUtil::CreateRunConfig` (`0x11988b20`), and
/// `RealProgramContinuator::EnqueueProgram` (`0x11a22dc0`).
///
/// # Arguments
///
/// * `req` - [`ContinuationDescriptorRequest`] to serialize.
///
/// # Errors
///
/// Returns [`LibTpuError::InvalidArgument`] if `parameter_hbm_addrs.len() > 4096` or any HBM address
/// is not aligned to `req.hbm_bytes_per_word`.
#[allow(clippy::cast_possible_truncation)]
pub fn encode_continuation_descriptor(
    req: &ContinuationDescriptorRequest<'_>,
) -> LibTpuResult<EncodedContinuationDescriptor> {
    if req.parameter_hbm_addrs.len() > 4096 {
        return Err(LibTpuError::InvalidArgument {
            parameter: "parameter_hbm_addrs",
            reason: format!(
                "Parameter count ({}) exceeds 4096-word continuation descriptor limit",
                req.parameter_hbm_addrs.len()
            ),
        });
    }
    let hbm_word = req.hbm_bytes_per_word.max(4);
    if !hbm_word.is_power_of_two() {
        return Err(LibTpuError::InvalidArgument {
            parameter: "hbm_bytes_per_word",
            reason: format!("hbm_bytes_per_word ({hbm_word}) must be a power of two"),
        });
    }
    for (name, addr) in [
        ("program_imem_hbm_addr", req.program_imem_hbm_addr),
        ("cmem_hbm_addr", req.cmem_hbm_addr),
        ("hbm_stack_addr", req.hbm_stack_addr),
    ] {
        if (addr % hbm_word) != 0 {
            return Err(LibTpuError::InvalidArgument {
                parameter: name,
                reason: format!("{name} ({addr:#x}) is not aligned to {hbm_word}-byte HBM word"),
            });
        }
    }
    for (idx, &addr) in req.parameter_hbm_addrs.iter().enumerate() {
        if (addr % hbm_word) != 0 {
            return Err(LibTpuError::InvalidArgument {
                parameter: "parameter_hbm_addrs",
                reason: format!(
                    "Parameter {idx} HBM address {addr:#x} is not aligned to {hbm_word}-byte HBM word"
                ),
            });
        }
    }
    let dma_granule = req.dma_granule_bytes.max(32).next_power_of_two();
    let pad_granule = dma_granule.max(MIN_CONTINUATION_DESCRIPTOR_BYTES);
    // Top-down `ReservedSmemFiller::FillCoreBuffer` (`0x11d9ed68` + `0x11d9ee20` / `0x11d9ef10` reverse copy):
    // When `xla_top_smem_header` is active:
    //   1. `SMEM[262116]` = `XLA_TOP_SMEM_PROFILER_SENTINEL` (`0xC0C0_C0C0`),
    //   2. `SMEM[262115..=262108]` = `8`-word XLA `SmemAbi` header (`hdr[0]` = `outputs[0]` / temp slab),
    //   3. `SMEM[262107 - idx]` = remaining buffer HBM word offsets (`inputs[0..N]` + `outputs[1..]`).
    let mut top_down_words = Vec::with_capacity(
        1 + XLA_USER_RESERVED_TOP_SMEM_WORDS + req.parameter_hbm_addrs.len(),
    );
    if let Some(mut hdr) = req.xla_top_smem_header {
        top_down_words.push(XLA_TOP_SMEM_PROFILER_SENTINEL);
        let tail_slice = if let Some(&first_addr) = req.parameter_hbm_addrs.first() {
            if hdr[0] == 0 {
                hdr[0] = (first_addr / hbm_word) as u32;
            }
            req.parameter_hbm_addrs.get(1..).unwrap_or(&[])
        } else {
            &[]
        };
        top_down_words.extend_from_slice(&hdr);
        for &hbm_byte_addr in tail_slice {
            top_down_words.push((hbm_byte_addr / hbm_word) as u32);
        }
    } else {
        for &hbm_byte_addr in req.parameter_hbm_addrs {
            top_down_words.push((hbm_byte_addr / hbm_word) as u32);
        }
    }
    let top_user_words = top_down_words.len();
    let active_words = RESERVED_SMEM_WORDS + top_user_words;
    let active_bytes = active_words * 4;
    let total_bytes = active_bytes.div_ceil(pad_granule) * pad_granule;
    let pad_bytes = total_bytes - active_bytes;
    let descriptor_granules = (total_bytes / dma_granule) as u32;
    let hbm_word_usize = usize::try_from(hbm_word).unwrap_or(512);
    let clamped_entry_bytes = if req.max_entry_point_bytes > 0 {
        req.program_imem_bytes.min(req.max_entry_point_bytes).max(1)
    } else {
        req.program_imem_bytes.max(1)
    };
    let entry_hbm_words = clamped_entry_bytes.div_ceil(hbm_word_usize) as u32;
    let program_hbm_base_word = (req.program_imem_hbm_addr / hbm_word) as u32;

    let mut bytes = vec![0_u8; total_bytes];
    for (idx, &word_val) in top_down_words.iter().enumerate() {
        let rev_slot = (top_user_words - 1) - idx;
        let off = pad_bytes + rev_slot * 4;
        if let Some(dst) = bytes.get_mut(off..off + 4) {
            dst.copy_from_slice(&word_val.to_le_bytes());
        }
    }

    // Tagged 21/21/22-bit `XPROF_PROGRAM_ID` words lifted from `ReservedSmemFiller::FillCoreBuffer` (`0x11d9ea44..0x11d9eac9`):
    let xprof0 = 0xE400_0000_u32 | ((req.program_fingerprint & 0x001F_FFFF) as u32);
    let xprof1 = 0xE800_0000_u32 | (((req.program_fingerprint >> 21) & 0x001F_FFFF) as u32);
    let xprof2 = 0xEC00_0000_u32 | (((req.program_fingerprint >> 42) & 0x003F_FFFF) as u32);

    // Upper 27 words (`[262117..262144)`)
    let rwords: [u32; RESERVED_SMEM_WORDS] = [
        0,                                                 // 262117: TENSOR_CORE_STACK_SIZE (0 for dense TC)
        0,                                                 // 262118: PROGRAM_SHARED_REGISTRY_OFFSET
        0,                                                 // 262119: HOST_STACK_OFFSET
        entry_hbm_words,                                   // 262120: PROGRAM_ENTRY_POINT_SIZE (in HBM words)
        program_hbm_base_word,                             // 262121: PROGRAM_ENTRY_POINT_ADDRESS (in HBM words)
        req.descriptor_state,                              // 262122: PROGRAM_DESCRIPTOR_STATE
        descriptor_granules,                               // 262123: PROGRAM_DESCRIPTOR_SIZE (in DMA granules)
        0, 0, 0, 0, 0, 0, 0, 0,                            // 262124..=262131: CROSS_PROGRAM_PREFETCH_SUCCESS (8)
        0,                                                 // 262132: LAUNCH_BARRIER_ID
        u32::from(req.same_as_last_program),               // 262133: SAME_AS_LAST_PROGRAM
        0,                                                 // 262134: CMEM_STACK_OFFSET
        (req.hbm_stack_addr / hbm_word) as u32,            // 262135: HBM_STACK_OFFSET (in HBM words)
        (req.cmem_hbm_addr / hbm_word) as u32,             // 262136: CMEM_OFFSET (in HBM words)
        program_hbm_base_word,                             // 262137: HBM_OFFSET (GetHeapWordOffset(HBM) @ 0x11d9e9b5)
        (req.run_id & 0x3FFF_FFFF) as u32,                 // 262138: RUN_ID_LOW
        (req.run_id >> 30) as u32,                         // 262139: RUN_ID_HIGH
        0,                                                 // 262140: OVERLAY_ADDRESS
        xprof0,                                            // 262141: XPROF_PROGRAM_ID[0]
        xprof1,                                            // 262142: XPROF_PROGRAM_ID[1]
        xprof2,                                            // 262143: XPROF_PROGRAM_ID[2]
    ];

    let tail_base = total_bytes - RESERVED_SMEM_WORDS * 4;
    for (idx, &w) in rwords.iter().enumerate() {
        let off = tail_base + idx * 4;
        if let Some(dst) = bytes.get_mut(off..off + 4) {
            dst.copy_from_slice(&w.to_le_bytes());
        }
    }

    let smem_total_bytes = u64::from(TENSORCORE_SMEM_TOTAL_WORDS) * 4;
    let smem_destination_byte_offset = smem_total_bytes.saturating_sub(total_bytes as u64);
    Ok(EncodedContinuationDescriptor {
        bytes,
        smem_destination_byte_offset,
        descriptor_granules,
    })
}

/// Extracts uncompressed `(code_imem_bytes, data_cmem_bytes)` from a decoded [`TpuCoreProgramProto`].
///
/// # Arguments
///
/// * `program` - Decoded [`TpuCoreProgramProto`].
///
/// # Errors
///
/// Returns [`LibTpuError`] if segment decompression fails or no `CODE` segment is present.
pub fn extract_core_program_code_and_data(
    program: &TpuCoreProgramProto,
) -> LibTpuResult<(Vec<u8>, Vec<u8>)> {
    let mut code = Vec::new();
    let mut data = Vec::new();
    for seg_set in &program.memory_segments {
        if seg_set.initialized_data.is_empty() {
            continue;
        }
        let decompressed =
            decode_memory_segment_payload(&seg_set.initialized_data, seg_set.compression)?;
        for seg in &seg_set.segments {
            if let Some(tpu_memory_segment_proto::Segment::InitializedDataRange(range)) =
                &seg.segment
            {
                let start = usize::try_from(range.start_byte_offset.max(0)).unwrap_or(0);
                let sz = usize::try_from(range.size.max(0)).unwrap_or(0);
                let Some(slice) = decompressed.get(start..start.saturating_add(sz)) else {
                    continue;
                };
                if seg.segment_type == (TpuSegmentTypeProto::TpuSegmentTypeCode as i32) {
                    code.extend_from_slice(slice);
                } else if seg.segment_type == (TpuSegmentTypeProto::TpuSegmentTypeData as i32) {
                    data.extend_from_slice(slice);
                }
            }
        }
    }
    if code.is_empty() {
        return Err(LibTpuError::InvalidArgument {
            parameter: "program",
            reason: String::from("TpuCoreProgramProto contains no initialized CODE segment"),
        });
    }
    Ok((code, data))
}

/// Configuration controlling `continuation_bootloader` staging and core bring-up on one physical chip.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ContinuationBootloaderLaunchConfig {
    /// Logical owning [`DeviceId`].
    pub device_id: DeviceId,
    /// Hardware [`TpuGeneration`].
    pub generation: TpuGeneration,
    /// Global chip ID (`SMEM[0] = CHIP_ID`).
    pub global_chip_id: u32,
    /// Packed `3D` physical chip bounds word (`SMEM[2]`).
    pub packed_chip_bounds: u32,
    /// First VF-assigned `HostSyncFlag` number (`SMEM[14] = host_sync_flag_base + core_idx`).
    pub host_sync_flag_base: u32,
    /// Whether Megacore / Megachip unified addressing is active.
    pub megacore_enabled: bool,
    /// Whether to also launch `SparseCore` (`SC0..SC_N`) bootloaders when available (`v5p`/`v6e`/`v7x`).
    pub launch_sparsecores: bool,
}

/// Summary of staged `continuation_bootloader` artifacts and started sequencers on one physical chip.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ContinuationBootloaderReport {
    /// Selected `TensorCore` bootloader archive filename.
    pub tc_bootloader_name: String,
    /// Uploaded `TensorCore` bootloader `CODE` byte size.
    pub tc_bootloader_code_bytes: usize,
    /// Physical HBM address where `TensorCore` bootloader `CODE` resides.
    pub tc_bootloader_hbm_addr: PhysicalHbmAddr,
    /// Number of `TensorCore` sequencers transitioned to running state (`1` or `2`).
    pub launched_tensor_cores: u8,
    /// Optional `SparseCore` bootloader archive filename (`v5p`/`v6e`/`v7x`).
    pub sc_bootloader_name: Option<String>,
    /// Number of `SparseCore` sequencers transitioned to running state (`0..=4`).
    pub launched_sparse_cores: u8,
}

/// Stateless helper loading `ReservedSmem` and starting `continuation_bootloader_program_*` on physical cores.
#[derive(Debug, Clone, Copy, Default)]
pub struct ContinuationBootloaderLoader;

impl ContinuationBootloaderLoader {
    /// Initializes `ReservedSmem`, resets `ContinuationQueue` `SyncFlag`s, uploads the embedded
    /// `continuation_bootloader` `CODE` into HBM + initial `IMEM`, and transitions `TC0` (plus
    /// `TC1` on dual-`TensorCore` chips and `SC0..SC_N` when requested) from halted to running.
    ///
    /// # Arguments
    ///
    /// * `dma_session` - Attached [`PhysicalChipDmaSession`].
    /// * `cfg` - [`ContinuationBootloaderLaunchConfig`].
    /// * `tc_bootloader_hbm_addr` - Destination [`PhysicalHbmAddr`] for `TensorCore` bootloader `CODE`.
    /// * `sc_bootloader_hbm_addr` - Destination [`PhysicalHbmAddr`] for optional `SparseCore` bootloader `CODE`.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] (`ContinuationBootloaderLaunchError` on core start failure) if any
    /// archive decode, HBM/SMEM/IMEM DMA, or run-control step fails.
    #[allow(clippy::too_many_lines, clippy::cast_possible_truncation)]
    pub fn initialize_and_launch(
        dma_session: &mut PhysicalChipDmaSession,
        cfg: &ContinuationBootloaderLaunchConfig,
        tc_bootloader_hbm_addr: PhysicalHbmAddr,
        sc_bootloader_hbm_addr: PhysicalHbmAddr,
    ) -> LibTpuResult<(TpuChipConfigProto, ContinuationBootloaderReport)> {
        let chip_cfg_name =
            canonical_chip_config_archive_name(cfg.generation, cfg.megacore_enabled);
        let chip_cfg = load_chip_config_by_archive_name(chip_cfg_name)?;
        let (tc_boot_name, tc_boot_proto) = load_continuation_bootloader_for_generation(
            cfg.generation,
            false,
            cfg.megacore_enabled,
        )?;
        let (tc_code, _tc_data) = extract_core_program_code_and_data(&tc_boot_proto)?;

        // 0. Ensure all `TensorCore` sequencers are halted (`fw_state != RUNNING`) BEFORE resetting
        //    `SyncFlag`s or writing `ReservedSmem` so re-attaching a client in the same process never
        //    races with a previously running `continuation_bootloader` polling loop.
        let tc_cores_to_launch = cfg.generation.tensor_cores_per_chip().clamp(1, 2) as u8;
        for core_idx in 0..tc_cores_to_launch {
            let core_enum = if core_idx == 0 {
                DeepseaFwCoreType::TensorCore0
            } else {
                DeepseaFwCoreType::TensorCore1
            };
            Self::halt_core_before_staging(
                dma_session,
                cfg.device_id,
                core_enum,
                core_idx,
                tc_boot_name,
            )?;
        }

        // 1. Upload `TensorCore` `continuation_bootloader` CODE into physical HBM once per chip
        dma_session.write_hbm(tc_bootloader_hbm_addr.0, &tc_code)?;

        // 2. Reset all reserved `TensorCore` Executor / ContinuationQueue / HostCommand / Overlay
        //    `SyncFlag`s (`0` + `[485..=511]` on `512`-flag `v4`–`v6e`, or `0`, `4013`, `4014`,
        //    `[4046..=4095]` on `4096`-flag `v7x`) plus per-core VF `HostSyncFlag` (`sflag_core_id = 3`).
        for core_idx in 0..tc_cores_to_launch {
            Self::reset_core_sync_flag(dma_session, 1, core_idx, 0)?;
            if cfg.generation == TpuGeneration::V7x {
                Self::reset_core_sync_flag(dma_session, 1, core_idx, 4013)?;
                Self::reset_core_sync_flag(dma_session, 1, core_idx, 4014)?;
                for sf_u16 in 4046_u16..=4095 {
                    Self::reset_core_sync_flag(dma_session, 1, core_idx, sf_u16)?;
                }
            } else {
                for sf_u16 in 485_u16..=511 {
                    Self::reset_core_sync_flag(dma_session, 1, core_idx, sf_u16)?;
                }
            }
            let host_sf = u16::try_from(
                cfg.host_sync_flag_base.saturating_add(u32::from(core_idx)),
            )
            .unwrap_or_else(|_| u16::from(core_idx));
            Self::reset_host_sync_flag(dma_session, host_sf);
        }

        // 3. Stage 512-byte-aligned low system SMEM (`[0..128)` = 512 B, including `SMEM[13..=15]`
        //    `QueuedHostCommandDispatcher` `HOST_COMMAND_IOVA_BASE` / `PRODUCER_HOST_SYNC_FLAG_NUMBER` /
        //    `CACHED_PRODUCER_OFFSET` per `TpuCoreCommonImpl::InitializeReservedSmem` @ `0x11a0ea35`),
        //    initial top-of-SMEM `ReservedSmem` (`[1_048_576 - 512 .. 1_048_576)`) with
        //    `SMEM[262,116] = 0xC0C0_C0C0` and `SMEM[262,137]` (`HBM_OFFSET`) =
        //    `tc_bootloader_hbm_addr / hbm_bytes_per_word` (so `continuation_bootloader`'s own
        //    `PC = 0..305` self-overlay reads its remaining chunks from `tc_bootloader_hbm_addr`
        //    rather than `HBM[0]`!), `SharedMemoryToCoreImemTransfer` (`HBM -> IMEM[0]`),
        //    `SetProgramCounter(0)`, and `Run`!
        let init_imem_len = (tc_code.len().div_ceil(512) * 512).min(65_536);
        let (hbm_bytes_per_word, _) =
            crate::hal::chip_config::hbm_word_and_dma_granule_bytes(cfg.generation);
        let tc_boot_hbm_word =
            u32::try_from(tc_bootloader_hbm_addr.0 / hbm_bytes_per_word.max(1)).unwrap_or(0);
        let mut initial_reserved_smem = [0_u8; 512];
        if let Some(s) = initial_reserved_smem.get_mut(400..404) {
            s.copy_from_slice(&XLA_TOP_SMEM_PROFILER_SENTINEL.to_le_bytes());
        }
        if let Some(s) = initial_reserved_smem.get_mut(484..488) {
            s.copy_from_slice(&tc_boot_hbm_word.to_le_bytes());
        }
        let reserved_smem_aligned_off = (u64::from(TENSORCORE_SMEM_TOTAL_WORDS) * 4) - 512;

        for core_idx in 0..tc_cores_to_launch {
            let core_enum = if core_idx == 0 {
                DeepseaFwCoreType::TensorCore0
            } else {
                DeepseaFwCoreType::TensorCore1
            };
            let host_cmd_iova_pfn = (dma_session.core_host_command_ring_iova(core_idx) >> 12) as u32;
            let host_sf_num = cfg.host_sync_flag_base.saturating_add(u32::from(core_idx));
            let mut low_smem = [0_u8; 512];
            if let Some(s) = low_smem.get_mut(0..4) {
                s.copy_from_slice(&cfg.global_chip_id.to_le_bytes());
            }
            if let Some(s) = low_smem.get_mut(4..8) {
                s.copy_from_slice(&u32::from(core_idx).to_le_bytes());
            }
            if let Some(s) = low_smem.get_mut(8..12) {
                s.copy_from_slice(&cfg.packed_chip_bounds.to_le_bytes());
            }
            let hc_base_off = (SMEM_WORD_HOST_COMMAND_IOVA_BASE as usize) * 4;
            if let Some(s) = low_smem.get_mut(hc_base_off..hc_base_off + 4) {
                s.copy_from_slice(&host_cmd_iova_pfn.to_le_bytes());
            }
            let hc_sf_off = (SMEM_WORD_HOST_COMMAND_PRODUCER_HOST_SYNC_FLAG_NUMBER as usize) * 4;
            if let Some(s) = low_smem.get_mut(hc_sf_off..hc_sf_off + 4) {
                s.copy_from_slice(&host_sf_num.to_le_bytes());
            }
            let hc_prod_off = (SMEM_WORD_HOST_COMMAND_CACHED_PRODUCER_OFFSET as usize) * 4;
            if let Some(s) = low_smem.get_mut(hc_prod_off..hc_prod_off + 4) {
                s.copy_from_slice(&0_u32.to_le_bytes());
            }

            dma_session.write_core_memory(core_enum, false, 0, &low_smem)?;
            dma_session.write_core_memory(
                core_enum,
                false,
                reserved_smem_aligned_off,
                &initial_reserved_smem,
            )?;
            Self::start_core_at_hbm_program(
                dma_session,
                cfg.device_id,
                core_enum,
                core_idx,
                tc_boot_name,
                tc_bootloader_hbm_addr.0,
                init_imem_len,
            )?;
        }

        // 4. Optional `SparseCore` (`SC0..SC_N`) bootloader staging & launch (`v5p`, `v6e`, `v7x`)
        let mut sc_bootloader_name = None;
        let mut launched_sparse_cores = 0_u8;
        if cfg.launch_sparsecores
            && cfg.generation.sparse_cores_per_chip() > 0
            && let Ok((sc_name, sc_proto)) = load_continuation_bootloader_for_generation(
                cfg.generation,
                true,
                cfg.megacore_enabled,
            )
        {
            let (sc_code, _) = extract_core_program_code_and_data(&sc_proto)?;
            dma_session.write_hbm(sc_bootloader_hbm_addr.0, &sc_code)?;
            let sc_count = cfg.generation.sparse_cores_per_chip().min(4) as u8;
            let sc_enums = [
                DeepseaFwCoreType::SparseCore0,
                DeepseaFwCoreType::SparseCore1,
                DeepseaFwCoreType::SparseCore2,
                DeepseaFwCoreType::SparseCore3,
            ];
            for (sc_idx, &sc_core) in sc_enums.iter().take(sc_count as usize).enumerate() {
                Self::reset_core_sync_flag(dma_session, 2, sc_idx as u8, 7161)?;
                Self::reset_core_sync_flag(dma_session, 2, sc_idx as u8, 1)?;
                Self::start_core_at_hbm_program(
                    dma_session,
                    cfg.device_id,
                    sc_core,
                    sc_idx as u8,
                    sc_name,
                    sc_bootloader_hbm_addr.0,
                    sc_code.len().min(65_536),
                )?;
                launched_sparse_cores += 1;
            }
            sc_bootloader_name = Some(String::from(sc_name));
        }

        Ok((
            chip_cfg,
            ContinuationBootloaderReport {
                tc_bootloader_name: String::from(tc_boot_name),
                tc_bootloader_code_bytes: tc_code.len(),
                tc_bootloader_hbm_addr,
                launched_tensor_cores: tc_cores_to_launch,
                sc_bootloader_name,
                launched_sparse_cores,
            },
        ))
    }

    /// Resets a VF `HostSyncFlag` (`kCoreMap` `proto_core = 2 -> sflag_core_id = 3`) to
    /// `(value = 0, done = false, public_access = true)` so `ContinuationEnvelope` `PC = 286..289`
    /// can update `0x2000 | host_sync_flag_number` over on-chip `HIB`.
    fn reset_host_sync_flag(
        dma_session: &mut PhysicalChipDmaSession,
        host_sync_flag_offset: u16,
    ) {
        if let PhysicalChipQueueDriver::Vf(fwq) = &mut dma_session.driver {
            let _ = fwq.mutate_sync_flag(
                3,
                0,
                host_sync_flag_offset,
                FwSyncFlagOp::SetPublicAccess,
                1,
                true,
            );
            let _ = fwq.mutate_sync_flag(
                3,
                0,
                host_sync_flag_offset,
                FwSyncFlagOp::Write,
                0,
                false,
            );
            let _ = fwq.mutate_sync_flag(
                3,
                0,
                host_sync_flag_offset,
                FwSyncFlagOp::SetDone,
                0,
                false,
            );
        }
    }

    /// Resets a core `SyncFlag` to `0` (`done = false`) across VF (`v5e`–`v7x`) or `UHI` (`v4`).
    fn reset_core_sync_flag(
        dma_session: &mut PhysicalChipDmaSession,
        sflag_core_id: u8,
        core_idx: u8,
        word_offset: u16,
    ) -> LibTpuResult<()> {
        match &mut dma_session.driver {
            PhysicalChipQueueDriver::Vf(fwq) => {
                let _ = fwq.mutate_sync_flag(
                    sflag_core_id,
                    core_idx,
                    word_offset,
                    FwSyncFlagOp::Write,
                    0,
                    false,
                )?;
                let _ = fwq.mutate_sync_flag(
                    sflag_core_id,
                    core_idx,
                    word_offset,
                    FwSyncFlagOp::SetDone,
                    0,
                    false,
                )?;
                Ok(())
            }
            PhysicalChipQueueDriver::PxcUhi(pxc) => {
                pxc.write_uhi_sync_flag(u32::from(word_offset), 0, false, true)
            }
        }
    }

    /// Halts `core` over VF `FirmwareRunControlCommand(Halt = 1)` and waits until `fw_state != 3`
    /// (`TpuVxcDriver::HaltCore` @ `0x11aea500`).
    fn halt_core_before_staging(
        dma_session: &mut PhysicalChipDmaSession,
        device_id: DeviceId,
        core: DeepseaFwCoreType,
        core_idx: u8,
        bootloader_name: &str,
    ) -> LibTpuResult<()> {
        if let PhysicalChipQueueDriver::Vf(fwq) = &mut dma_session.driver {
            let _ = fwq
                .control_core(core, FwRunControlAction::Halt, true, 0)
                .map_err(|err| {
                    LibTpuError::continuation_bootloader_launch_error(
                        device_id.0,
                        core_idx,
                        String::from(bootloader_name),
                        0,
                        format!("Halt before bootloader launch failed: {err}"),
                    )
                })?;
            let halt_deadline = std::time::Instant::now() + std::time::Duration::from_millis(25);
            while fwq
                .query_core_run_status_with_raw(core)
                .is_ok_and(|(running, _)| running)
                && std::time::Instant::now() < halt_deadline
            {
                std::thread::sleep(std::time::Duration::from_micros(10));
            }
        }
        Ok(())
    }

    /// Executes the exact lifted `TpuCoreVxcDriverImpl::RunProgramFromHaltedState` (`0x119e1570`) +
    /// `TpuVxcDriver::StartCoreProgram` (`0x11ae9c20`) sequence:
    /// 1. Ensure `core` is halted (`FirmwareRunControlCommand(Halt = 1)`),
    /// 2. `SharedMemoryToCoreImemTransfer` (`HBM -> Core::IMEM[0]`, `init_imem_bytes`),
    /// 3. `AsyncCore::SetProgramCounter(0)` (`FirmwareRunControlCommand(SetProgramCounter = 6, pc = 0)`),
    /// 4. `AsyncCore::IssueRunCommand(Run = 2)` (`FirmwareRunControlCommand(Run = 2)`).
    fn start_core_at_hbm_program(
        dma_session: &mut PhysicalChipDmaSession,
        device_id: DeviceId,
        core: DeepseaFwCoreType,
        core_idx: u8,
        bootloader_name: &str,
        program_hbm_addr: u64,
        init_imem_bytes: usize,
    ) -> LibTpuResult<()> {
        Self::halt_core_before_staging(dma_session, device_id, core, core_idx, bootloader_name)?;

        dma_session
            .copy_hbm_to_core_imem(program_hbm_addr, core, 0, init_imem_bytes)
            .map_err(|err| {
                LibTpuError::continuation_bootloader_launch_error(
                    device_id.0,
                    core_idx,
                    String::from(bootloader_name),
                    0,
                    format!("SharedMemoryToCoreImemTransfer failed: {err}"),
                )
            })?;

        match &mut dma_session.driver {
            PhysicalChipQueueDriver::PxcUhi(pxc) => {
                let pxc_core = if core_idx == 1 {
                    PxcCoreId::TensorCore1
                } else {
                    PxcCoreId::TensorCore0
                };
                return pxc
                    .run_program_from_halted_state(pxc_core, program_hbm_addr)
                    .map_err(|err| {
                        LibTpuError::continuation_bootloader_launch_error(
                            device_id.0,
                            core_idx,
                            String::from(bootloader_name),
                            0,
                            format!("PXC RunProgramFromHaltedState failed: {err}"),
                        )
                    });
            }
            PhysicalChipQueueDriver::Vf(fwq) => {
                let _ = fwq
                    .set_core_program_counter(core, 0)
                    .map_err(|err| {
                        LibTpuError::continuation_bootloader_launch_error(
                            device_id.0,
                            core_idx,
                            String::from(bootloader_name),
                            0,
                            format!("SetProgramCounter(0) failed: {err}"),
                        )
                    })?;
                let _ = fwq
                    .control_core(core, FwRunControlAction::Run, false, 0)
                    .map_err(|err| {
                        LibTpuError::continuation_bootloader_launch_error(
                            device_id.0,
                            core_idx,
                            String::from(bootloader_name),
                            0,
                            format!("RunControl(Run) failed: {err}"),
                        )
                    })?;
                let run_deadline =
                    std::time::Instant::now() + std::time::Duration::from_millis(25);
                let mut last_raw_status = 0_u64;
                let mut is_running = false;
                loop {
                    let (running, raw_lo) =
                        fwq.query_core_run_status_with_raw(core).map_err(|err| {
                            LibTpuError::continuation_bootloader_launch_error(
                                device_id.0,
                                core_idx,
                                String::from(bootloader_name),
                                last_raw_status,
                                format!("RunStatus query failed: {err}"),
                            )
                        })?;
                    last_raw_status = raw_lo;
                    if running {
                        is_running = true;
                        break;
                    }
                    if std::time::Instant::now() >= run_deadline {
                        break;
                    }
                    std::thread::sleep(std::time::Duration::from_micros(10));
                }
                if !is_running {
                    return Err(LibTpuError::continuation_bootloader_launch_error(
                        device_id.0,
                        core_idx,
                        String::from(bootloader_name),
                        last_raw_status,
                        format!(
                            "Sequencer did not enter RUNNING state (fw_state == 3) after RunControl(Run); raw RunStatus={last_raw_status:#x}"
                        ),
                    ));
                }
            }
        }
        Ok(())
    }
}
