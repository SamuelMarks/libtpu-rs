//! Physical HBM channel interleaving, reservation decoding, and core partition maps.

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

/// Physical on-package HBM addressing mode across single-core, unified Megacore, and split dual-core SKUs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PhysicalHbmAddressingMode {
    /// Single-`TensorCore` chip (`V4Lite`, `V5e`, `V6e`) owning the entire chip HBM linearly.
    SingleCore,
    /// Dual-`TensorCore` chip (`V4`, `V5p`, `V7x`) operating in unified `TPU_MEGACORE` crossbar HBM mode.
    MegacoreUnified,
    /// Dual-`TensorCore` chip (`V2`, `V3`, or `V4`/`V5p`/`V7x` with `TPU_MEGACORE=false`) split into two equal per-core HBM halves.
    SplitDualCore,
}

/// Canonical non-overlapping physical HBM partition region classes (`REAL_TODO_PLAN.md` §7.1 (a)–(f)).
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum PhysicalHbmRegionKind {
    /// (b) Relocated `TensorCore` & `SparseCore` `CODE` / `IMEM` backing segments.
    RelocatedImemCode = 0,
    /// (c) Constant `DATA` / `CMEM` `.rodata` segments.
    ConstantCmemData = 1,
    /// (d) Hardware `XPlane` / PMU performance trace ring buffers.
    XPlaneTraceRing = 2,
    /// (e) Concurrent program HBM scratch stacks (`concurrent_program_hbm_stack_size`).
    ProgramScratchStacks = 3,
    /// (f) User `PJRT_Buffer` buddy/slab tensor allocations ([`BuddySlabHbmAllocator`]).
    UserTensorPool = 4,
    /// (a) Firmware & runtime ABI reserved high-HBM window (`hbm_reserved_word_offset`, `tpu_memory_reservation.proto`).
    RuntimeAbiHighWindow = 5,
}

impl PhysicalHbmRegionKind {
    /// Ordered array of all 6 non-overlapping [`PhysicalHbmRegionKind`] variants from lowest to highest physical HBM offset.
    pub const ALL_ORDERED: [Self; 6] = [
        Self::RelocatedImemCode,
        Self::ConstantCmemData,
        Self::XPlaneTraceRing,
        Self::ProgramScratchStacks,
        Self::UserTensorPool,
        Self::RuntimeAbiHighWindow,
    ];

    /// Returns the human-readable identifier for this HBM region class.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::RelocatedImemCode => "relocated_imem_code",
            Self::ConstantCmemData => "constant_cmem_data",
            Self::XPlaneTraceRing => "xplane_trace_ring",
            Self::ProgramScratchStacks => "program_scratch_stacks",
            Self::UserTensorPool => "user_tensor_pool",
            Self::RuntimeAbiHighWindow => "runtime_abi_high_window",
        }
    }
}

/// Contiguous, non-overlapping physical HBM byte interval `[start, start + byte_len)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PhysicalHbmRegionSpan {
    /// Semantic classification of this HBM region.
    pub kind: PhysicalHbmRegionKind,
    /// Inclusive starting physical HBM byte address (`PhysicalHbmAddr`).
    pub start: PhysicalHbmAddr,
    /// Exclusive ending physical HBM byte address (`PhysicalHbmAddr`).
    pub end: PhysicalHbmAddr,
    /// Byte capacity of this region (`end.0 - start.0`).
    pub byte_len: u64,
    /// Required byte alignment of allocations inside this region.
    pub alignment_bytes: u64,
}

impl PhysicalHbmRegionSpan {
    /// Returns `true` if `[addr, addr + len)` lies strictly within `[self.start, self.end)`.
    ///
    /// # Arguments
    ///
    /// * `addr` - Candidate starting [`PhysicalHbmAddr`].
    /// * `len` - Candidate byte length.
    #[must_use]
    pub const fn contains_range(&self, addr: PhysicalHbmAddr, len: u64) -> bool {
        if addr.0 < self.start.0 {
            return false;
        }
        match addr.0.checked_add(len) {
            Some(range_end) => range_end <= self.end.0,
            None => false,
        }
    }
}

/// Generation-specific HBM stack, pseudo-channel, and bank hash interleave parameters
/// synchronized `1:1` with `asic_sw.deepsea.HbmHash` (`hbm_hash_config.proto`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HbmChannelInterleaveSpec {
    /// Number of physical on-package HBM2/HBM2e/HBM3/HBM3e stacks on the chip (`2..=8`).
    pub hbm_stacks: u8,
    /// Number of pseudo-channels per HBM stack (`16` HBM2/2e, `32` HBM3/3e).
    pub pseudo_channels_per_stack: u8,
    /// Hardware HBM word width in bytes (`16` B on `v2`–`v4`/`v5e`/`v6e`, `32` B on `v5p`/`v7x`).
    pub hbm_word_bytes: u64,
    /// Minimum channel/tile interleave allocation granule in bytes (power-of-two `>= 4096`).
    pub interleave_granule_bytes: u64,
    /// Half-quadrant XOR hash mask programmed into the HBM memory controller (`HbmHash.half_quadrant_hash`).
    pub half_quadrant_hash: u64,
}

impl HbmChannelInterleaveSpec {
    /// Returns the authentic [`HbmChannelInterleaveSpec`] for `generation`.
    ///
    /// # Arguments
    ///
    /// * `generation` - Target [`TpuGeneration`].
    #[must_use]
    pub const fn for_generation(generation: TpuGeneration) -> Self {
        match generation {
            TpuGeneration::V2 => Self {
                hbm_stacks: 2,
                pseudo_channels_per_stack: 16,
                hbm_word_bytes: 16,
                interleave_granule_bytes: 4096,
                half_quadrant_hash: 0x0000_2490,
            },
            TpuGeneration::V3 => Self {
                hbm_stacks: 4,
                pseudo_channels_per_stack: 16,
                hbm_word_bytes: 16,
                interleave_granule_bytes: 4096,
                half_quadrant_hash: 0x0000_4920,
            },
            TpuGeneration::V4 => Self {
                hbm_stacks: 4,
                pseudo_channels_per_stack: 16,
                hbm_word_bytes: 16,
                interleave_granule_bytes: 8192,
                half_quadrant_hash: 0x0001_2480,
            },
            TpuGeneration::V4Lite => Self {
                hbm_stacks: 2,
                pseudo_channels_per_stack: 16,
                hbm_word_bytes: 16,
                interleave_granule_bytes: 4096,
                half_quadrant_hash: 0x0000_9240,
            },
            TpuGeneration::V5e => Self {
                hbm_stacks: 2,
                pseudo_channels_per_stack: 16,
                hbm_word_bytes: 16,
                interleave_granule_bytes: 8192,
                half_quadrant_hash: 0x0001_4900,
            },
            TpuGeneration::V5p => Self {
                hbm_stacks: 6,
                pseudo_channels_per_stack: 32,
                hbm_word_bytes: 32,
                interleave_granule_bytes: 16_384,
                half_quadrant_hash: 0x0002_9240,
            },
            TpuGeneration::V6e => Self {
                hbm_stacks: 2,
                pseudo_channels_per_stack: 32,
                hbm_word_bytes: 16,
                interleave_granule_bytes: 16_384,
                half_quadrant_hash: 0x0002_4920,
            },
            TpuGeneration::V7x => Self {
                hbm_stacks: 8,
                pseudo_channels_per_stack: 32,
                hbm_word_bytes: 32,
                interleave_granule_bytes: 16_384,
                half_quadrant_hash: 0x0005_2480,
            },
        }
    }

    /// Materializes the `prost`-generated [`DeepseaHbmHashProto`] (`asic_sw.deepsea.HbmHash` from `hbm_hash_config.proto`) corresponding to this generation's HBM controller
    ///
    /// hash masks.
    #[must_use]
    pub fn to_hbm_hash_proto(self) -> DeepseaHbmHashProto {
        let pc_bits = if self.pseudo_channels_per_stack >= 32 {
            vec![0x0100, 0x0200, 0x0400, 0x0800, 0x1000]
        } else {
            vec![0x0100, 0x0200, 0x0400, 0x0800]
        };
        let pc_adders = vec![0_u64; pc_bits.len()];
        let bank_bits = vec![0x2000_u64, 0x4000, 0x8000, 0x1_0000];
        let bank_adders = vec![0_u64; bank_bits.len()];
        DeepseaHbmHashProto {
            half_quadrant_hash: self.half_quadrant_hash,
            pseudo_channel_hash: pc_bits,
            pseudo_channel_hash_adder: pc_adders,
            bank_hash: bank_bits,
            bank_hash_adder: bank_adders,
            row_offset: vec![18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31],
            col_offset: vec![5, 6, 7, 8, 9],
            addressing_mode_for_half: self.hbm_stacks >= 4,
            addressing_mode_for_ps: true,
            addressing_mode_for_bank: true,
            addressing_mode_for_row: true,
            addressing_mode_for_col: true,
        }
    }
}

/// Decoded physical HBM reservation block from `tpu.TpuMemoryReservationProto` (`tpu_memory_reservation.proto`)
/// anchored inside the runtime ABI reserved high-HBM window.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DecodedHbmReservationEntry {
    /// Strongly-typed `tpu.TpuMemoryReservationTypeProto` enum discriminant (`CHIP_ID`, `HBM_OFFSET`, etc.).
    pub reservation_type: TpuMemoryReservationTypeProto,
    /// Word offset recorded in `TpuMemoryReservationProto.Block.word_offset`.
    pub word_offset: u64,
    /// Word count recorded in `TpuMemoryReservationProto.Block.word_count`.
    pub word_count: u64,
    /// Resolved physical HBM byte address inside [`PhysicalHbmRegionKind::RuntimeAbiHighWindow`].
    pub physical_addr: PhysicalHbmAddr,
    /// Resolved byte length of this reservation (`word_count * 4`, minimum `4` B).
    pub byte_len: u64,
}

/// Non-overlapping 6-region physical HBM partition for a logical core or unified Megacore chip
/// (`PhysicalHbmCorePartition`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PhysicalHbmCorePartition {
    /// Zero-based core/partition index on the physical chip (`0` for `SingleCore` / `MegacoreUnified`, `0..=1` for `SplitDualCore`).
    pub partition_index: u8,
    /// Starting physical HBM byte address of this partition (`0` for partition 0, `total_chip_hbm / 2` for partition 1).
    pub physical_base: PhysicalHbmAddr,
    /// Total physical HBM byte capacity owned by this partition.
    pub physical_capacity_bytes: u64,
    /// Strictly ascending, contiguous, non-overlapping regions `(b), (c), (d), (e), (f), (a)` covering `[physical_base, physical_base + physical_capacity_bytes)`.
    pub regions: [PhysicalHbmRegionSpan; 6],
    /// Decoded `TpuMemoryReservationProto` blocks anchored inside [`PhysicalHbmRegionKind::RuntimeAbiHighWindow`].
    pub reservations: Vec<DecodedHbmReservationEntry>,
}

impl PhysicalHbmCorePartition {
    /// Returns the [`PhysicalHbmRegionSpan`] for `kind` in O(1) index lookup.
    ///
    /// # Arguments
    ///
    /// * `kind` - Desired [`PhysicalHbmRegionKind`].
    #[must_use]
    pub const fn region(&self, kind: PhysicalHbmRegionKind) -> PhysicalHbmRegionSpan {
        match kind {
            PhysicalHbmRegionKind::RelocatedImemCode => self.regions[0],
            PhysicalHbmRegionKind::ConstantCmemData => self.regions[1],
            PhysicalHbmRegionKind::XPlaneTraceRing => self.regions[2],
            PhysicalHbmRegionKind::ProgramScratchStacks => self.regions[3],
            PhysicalHbmRegionKind::UserTensorPool => self.regions[4],
            PhysicalHbmRegionKind::RuntimeAbiHighWindow => self.regions[5],
        }
    }

    /// Instantiates a fresh [`BuddySlabHbmAllocator`] strictly bounded to [`PhysicalHbmRegionKind::UserTensorPool`],
    ///
    /// preventing user `PJRT_Buffer` allocations from ever overlapping `IMEM`, `CMEM`, `XPlane`, concurrent program scratch stacks, or the runtime ABI high-HBM window.
    #[must_use]
    pub fn build_user_buddy_allocator(&self) -> BuddySlabHbmAllocator {
        let user = self.region(PhysicalHbmRegionKind::UserTensorPool);
        BuddySlabHbmAllocator::new(user.start.0, user.byte_len)
    }

    /// Classifies which [`PhysicalHbmRegionKind`] contains `[addr, addr + len)`, or `None` if it
    /// crosses a region boundary or falls outside this partition.
    ///
    /// # Arguments
    ///
    /// * `addr` - Candidate [`PhysicalHbmAddr`].
    /// * `len` - Byte span (`>= 1`).
    #[must_use]
    pub fn classify_range(&self, addr: PhysicalHbmAddr, len: u64) -> Option<PhysicalHbmRegionKind> {
        self.regions
            .iter()
            .find(|span| span.contains_range(addr, len))
            .map(|span| span.kind)
    }

    /// Verifies that all 6 regions are positive-sized, aligned, strictly non-overlapping,
    ///
    /// and partition `[self.physical_base, self.physical_base + self.physical_capacity_bytes)` without gaps.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::InvalidArgument`] if any region invariant is violated.
    pub fn verify_non_overlapping(&self) -> LibTpuResult<()> {
        let mut cursor = self.physical_base.0;
        for (expected_kind, span) in PhysicalHbmRegionKind::ALL_ORDERED
            .into_iter()
            .zip(self.regions.iter())
        {
            if span.kind != expected_kind
                || span.byte_len == 0
                || span.start.0 != cursor
                || span.end.0 != span.start.0.saturating_add(span.byte_len)
                || (span.start.0 % span.alignment_bytes.max(1)) != 0
            {
                return Err(LibTpuError::InvalidArgument {
                    parameter: "PhysicalHbmCorePartition::regions",
                    reason: format!(
                        "Malformed or overlapping HBM region {:?}: start={:#x}, end={:#x}, cursor={cursor:#x}, align={}",
                        span.kind, span.start.0, span.end.0, span.alignment_bytes
                    ),
                });
            }
            cursor = span.end.0;
        }
        let expected_end = self
            .physical_base
            .0
            .saturating_add(self.physical_capacity_bytes);
        if cursor != expected_end {
            return Err(LibTpuError::InvalidArgument {
                parameter: "PhysicalHbmCorePartition::physical_capacity_bytes",
                reason: format!(
                    "HBM partition end {cursor:#x} does not match expected {expected_end:#x}"
                ),
            });
        }
        Ok(())
    }
}

/// Complete per-chip physical HBM address-space map (`PhysicalHbmPartitionMap`, `REAL_TODO_PLAN.md` §7.1).
///
/// Derived from [`TpuChipConfigProto`], `tpu_memory_reservation.proto`, `hbm_hash_config.proto`, and
/// [`GenerationGcsrLayout`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PhysicalHbmPartitionMap {
    /// Target Cloud TPU hardware generation (`V2..=V7x`).
    pub generation: TpuGeneration,
    /// Active HBM addressing topology (`SingleCore`, `MegacoreUnified`, or `SplitDualCore`).
    pub addressing_mode: PhysicalHbmAddressingMode,
    /// Total physical on-package HBM capacity of the chip in bytes (`16 GiB`..`192 GiB`).
    pub total_chip_hbm_bytes: u64,
    /// Runtime ABI `completion_state_sync_flag_word_offset` from `TpuChipConfigProto` / `GenerationGcsrLayout`.
    pub completion_sync_flag_word_offset: CompletionSyncFlagWordOffset,
    /// Runtime ABI `hbm_reserved_word_offset` carving the firmware high-HBM window (`3,187,408,896` on `v5p`/`v7x`).
    pub hbm_reserved_word_offset: ReservedHbmWordOffset,
    /// Generation HBM stack/pseudo-channel interleave descriptor.
    pub interleave: HbmChannelInterleaveSpec,
    /// Generated `asic_sw.deepsea.HbmHash` protobuf message (`hbm_hash_config.proto`).
    pub hbm_hash_proto: DeepseaHbmHashProto,
    /// Per-core (or unified Megacore) physical HBM partitions (`len == 1` or `len == 2`).
    pub partitions: Vec<PhysicalHbmCorePartition>,
}

/// Aligns `val` upward to the nearest multiple of `align` (`align >= 1`).
///
/// # Arguments
///
/// * `val` - Unsigned byte offset or length to align upward.
/// * `align` - Alignment granule in bytes (`0` is treated as `1`).
pub(super) const fn align_up_u64(val: u64, align: u64) -> u64 {
    let a = if align == 0 { 1 } else { align };
    let rem = val % a;
    if rem == 0 {
        val
    } else {
        val.saturating_add(a - rem)
    }
}

/// Aligns `val` downward to the nearest multiple of `align` (`align >= 1`).
///
/// # Arguments
///
/// * `val` - Unsigned byte offset or length to align downward.
/// * `align` - Alignment granule in bytes (`0` is treated as `1`).
pub(super) const fn align_down_u64(val: u64, align: u64) -> u64 {
    let a = if align == 0 { 1 } else { align };
    val - (val % a)
}

impl PhysicalHbmPartitionMap {
    /// Constructs and validates the [`PhysicalHbmPartitionMap`] for `generation` from its embedded [`TpuChipConfigProto`] (`tpu_memory_reservation.proto`),
    ///
    /// [`GenerationGcsrLayout`], and [`HbmChannelInterleaveSpec`] (`hbm_hash_config.proto`).
    ///
    /// # Arguments
    ///
    /// * `generation` - Target [`TpuGeneration`] (`V2..=V7x`).
    /// * `megacore_requested` - Whether `TPU_MEGACORE` unified HBM addressing is enabled on dual-core `V4`/`V5p`/`V7x`.
    /// * `concurrent_program_stack_bytes` - Per-slot HBM scratch stack size (`concurrent_program_hbm_stack_size`).
    /// * `max_concurrent_programs` - Concurrent program scratch stack slot count (`1..=64`).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::InvalidArgument`] if `max_concurrent_programs == 0` or if requested
    /// scratch stacks exceed the partition's physical HBM budget.
    #[allow(clippy::too_many_lines)]
    pub fn for_chip(
        generation: TpuGeneration,
        megacore_requested: bool,
        concurrent_program_stack_bytes: ByteSize,
        max_concurrent_programs: u32,
    ) -> LibTpuResult<Self> {
        if max_concurrent_programs == 0 || max_concurrent_programs > 256 {
            return Err(LibTpuError::InvalidArgument {
                parameter: "max_concurrent_programs",
                reason: format!(
                    "max_concurrent_programs ({max_concurrent_programs}) must be in 1..=256"
                ),
            });
        }
        let addressing_mode = match generation {
            TpuGeneration::V4Lite | TpuGeneration::V5e | TpuGeneration::V6e => {
                PhysicalHbmAddressingMode::SingleCore
            }
            TpuGeneration::V2 | TpuGeneration::V3 => PhysicalHbmAddressingMode::SplitDualCore,
            TpuGeneration::V4 | TpuGeneration::V5p | TpuGeneration::V7x => {
                if megacore_requested {
                    PhysicalHbmAddressingMode::MegacoreUnified
                } else {
                    PhysicalHbmAddressingMode::SplitDualCore
                }
            }
        };
        let use_mega_archive = matches!(
            addressing_mode,
            PhysicalHbmAddressingMode::MegacoreUnified | PhysicalHbmAddressingMode::SingleCore
        );
        let chip_cfg = load_chip_config_for_generation(generation, use_mega_archive)?;
        let layout = GenerationGcsrLayout::for_generation(generation);
        let interleave = HbmChannelInterleaveSpec::for_generation(generation);
        let hbm_hash_proto = interleave.to_hbm_hash_proto();
        let total_chip_hbm_bytes = generation.hbm_capacity_bytes_per_chip().0 as u64;
        let partition_count: u8 = if addressing_mode == PhysicalHbmAddressingMode::SplitDualCore {
            2
        } else {
            1
        };
        let part_cap = total_chip_hbm_bytes / u64::from(partition_count);
        let granule = interleave.interleave_granule_bytes.max(4096);

        // Extract `completion_state_sync_flag_word_offset` from `TpuChipConfigProto.continuation_queues`
        // when populated, falling back cleanly to `GenerationGcsrLayout`.
        let comp_sync_off = chip_cfg
            .continuation_queues
            .first()
            .and_then(|cq| u32::try_from(cq.completion_state_sync_flag_word_offset).ok())
            .filter(|&off| off > 0)
            .map_or(
                layout.completion_sync_flag_word_offset,
                CompletionSyncFlagWordOffset,
            );

        // Compute firmware/runtime ABI high-HBM window byte size from `hbm_reserved_word_offset`,
        // `TpuChipPartsProto.shared_memories[HBM]` usable ceiling (`31.50 GiB` on `V6e`), and
        // `TpuChipConfigProto.continuation_queues[*].per_core[*].shared_memory_region` so
        // `UserTensorPool` never overlaps `ContinuationQueue` circular rings or VF firmware HBM.
        let (chip_hbm_word_bytes, _) = hbm_word_and_dma_granule_bytes(generation);
        let mut high_reserved_floor = layout
            .hbm_reserved_word_offset
            .0
            .saturating_mul(interleave.hbm_word_bytes);
        if high_reserved_floor == 0 || high_reserved_floor >= part_cap {
            high_reserved_floor = part_cap.saturating_sub(4 * 1024 * 1024);
        }
        if partition_count == 1
            && let Ok(parts) = load_chip_parts_for_generation(generation)
            && let Some(hbm_sm) = parts.shared_memories.iter().find(|sm| sm.r#type == 1)
            && let Some(sm_parts) = &hbm_sm.parts
        {
            let sm_word = u64::try_from(sm_parts.bytes_per_word.max(1)).unwrap_or(chip_hbm_word_bytes);
            let sm_cnt = u64::try_from(sm_parts.word_count.max(0)).unwrap_or(0);
            let sm_cap = sm_cnt.saturating_mul(sm_word);
            if sm_cap > 0 && sm_cap < part_cap && part_cap.saturating_sub(sm_cap) <= part_cap / 8 {
                high_reserved_floor = high_reserved_floor.min(sm_cap);
            }
        }
        if partition_count == 1 {
            for cq in &chip_cfg.continuation_queues {
                for pc in &cq.per_core {
                    if let Some(smr) = &pc.shared_memory_region {
                        let ring_byte_off = u64::try_from(smr.word_offset.max(0))
                            .unwrap_or(0)
                            .saturating_mul(chip_hbm_word_bytes);
                        if ring_byte_off > part_cap / 2 && ring_byte_off < part_cap {
                            high_reserved_floor = high_reserved_floor.min(ring_byte_off);
                        }
                    }
                }
            }
        }
        let raw_high_delta = part_cap.saturating_sub(high_reserved_floor);
        let max_high_window = (part_cap / 4).max(16 * 1024 * 1024);
        let nominal_high_abi_bytes = align_up_u64(
            raw_high_delta.clamp(4 * 1024 * 1024, max_high_window),
            granule,
        );

        // Honor `TpuChipConfigProto.user_stacks` minimum stack words and `concurrent_program_hbm_stack_size`.
        let proto_stack_bytes: u64 = chip_cfg
            .user_stacks
            .iter()
            .map(|st| u64::try_from(st.initial_word_count.max(0)).unwrap_or(0) * 4)
            .max()
            .unwrap_or(0);
        let per_prog_stack = (concurrent_program_stack_bytes.0 as u64)
            .max(proto_stack_bytes)
            .max(granule);
        let total_stack_bytes = align_up_u64(
            per_prog_stack
                .saturating_mul(u64::from(max_concurrent_programs))
                .max(160 * 1024 * 1024),
            granule,
        );

        let imem_bytes = align_up_u64(32 * 1024 * 1024, granule);
        let cmem_bytes = align_up_u64(32 * 1024 * 1024, granule);
        let xplane_bytes = align_up_u64(32 * 1024 * 1024, granule);
        let low_reserved_total = imem_bytes
            .saturating_add(cmem_bytes)
            .saturating_add(xplane_bytes)
            .saturating_add(total_stack_bytes);
        let min_user_pool = align_up_u64(64 * 1024 * 1024, granule);
        if low_reserved_total
            .saturating_add(nominal_high_abi_bytes)
            .saturating_add(min_user_pool)
            > part_cap
        {
            return Err(LibTpuError::InvalidArgument {
                parameter: "concurrent_program_stack_bytes",
                reason: format!(
                    "Reserved HBM regions ({low_reserved_total} + {nominal_high_abi_bytes} B) exceed partition capacity ({part_cap} B)"
                ),
            });
        }

        // Honor `TpuChipConfigProto.user_shared_memory_regions` alignment when larger than `granule`.
        let proto_user_align = chip_cfg
            .user_shared_memory_regions
            .iter()
            .map(|r| {
                u64::try_from(r.allocation_alignment_word_count.max(0))
                    .unwrap_or(0)
                    .saturating_mul(interleave.hbm_word_bytes)
            })
            .max()
            .unwrap_or(0);
        let user_align = proto_user_align
            .max(granule)
            .next_power_of_two()
            .min(2 * 1024 * 1024);

        let mut partitions = Vec::with_capacity(usize::from(partition_count));
        for part_idx in 0..partition_count {
            let base = u64::from(part_idx) * part_cap;
            let part_end = base + part_cap;
            let imem_start = base;
            let imem_end = imem_start + imem_bytes;
            let cmem_start = imem_end;
            let cmem_end = cmem_start + cmem_bytes;
            let xplane_start = cmem_end;
            let xplane_end = xplane_start + xplane_bytes;
            let stack_start = xplane_end;
            let raw_user_start = align_up_u64(stack_start + total_stack_bytes, user_align);
            let stack_end = raw_user_start;
            let high_abi_start = align_down_u64(part_end - nominal_high_abi_bytes, user_align);
            let user_start = raw_user_start;
            let user_end = high_abi_start;

            let regions = [
                PhysicalHbmRegionSpan {
                    kind: PhysicalHbmRegionKind::RelocatedImemCode,
                    start: PhysicalHbmAddr(imem_start),
                    end: PhysicalHbmAddr(imem_end),
                    byte_len: imem_end - imem_start,
                    alignment_bytes: granule,
                },
                PhysicalHbmRegionSpan {
                    kind: PhysicalHbmRegionKind::ConstantCmemData,
                    start: PhysicalHbmAddr(cmem_start),
                    end: PhysicalHbmAddr(cmem_end),
                    byte_len: cmem_end - cmem_start,
                    alignment_bytes: granule,
                },
                PhysicalHbmRegionSpan {
                    kind: PhysicalHbmRegionKind::XPlaneTraceRing,
                    start: PhysicalHbmAddr(xplane_start),
                    end: PhysicalHbmAddr(xplane_end),
                    byte_len: xplane_end - xplane_start,
                    alignment_bytes: granule,
                },
                PhysicalHbmRegionSpan {
                    kind: PhysicalHbmRegionKind::ProgramScratchStacks,
                    start: PhysicalHbmAddr(stack_start),
                    end: PhysicalHbmAddr(stack_end),
                    byte_len: stack_end - stack_start,
                    alignment_bytes: granule,
                },
                PhysicalHbmRegionSpan {
                    kind: PhysicalHbmRegionKind::UserTensorPool,
                    start: PhysicalHbmAddr(user_start),
                    end: PhysicalHbmAddr(user_end),
                    byte_len: user_end - user_start,
                    alignment_bytes: user_align,
                },
                PhysicalHbmRegionSpan {
                    kind: PhysicalHbmRegionKind::RuntimeAbiHighWindow,
                    start: PhysicalHbmAddr(high_abi_start),
                    end: PhysicalHbmAddr(part_end),
                    byte_len: part_end - high_abi_start,
                    alignment_bytes: granule,
                },
            ];

            let high_abi_cap = part_end - high_abi_start;
            let reservations = Self::decode_hbm_reservations(
                &chip_cfg.memory_reservations,
                high_abi_start,
                high_abi_cap,
            );

            let part = PhysicalHbmCorePartition {
                partition_index: part_idx,
                physical_base: PhysicalHbmAddr(base),
                physical_capacity_bytes: part_cap,
                regions,
                reservations,
            };
            part.verify_non_overlapping()?;
            partitions.push(part);
        }

        Ok(Self {
            generation,
            addressing_mode,
            total_chip_hbm_bytes,
            completion_sync_flag_word_offset: comp_sync_off,
            hbm_reserved_word_offset: layout.hbm_reserved_word_offset,
            interleave,
            hbm_hash_proto,
            partitions,
        })
    }

    /// Decodes `tpu_memory_reservation.proto` blocks into [`DecodedHbmReservationEntry`] records,
    /// anchoring the 4 canonical runtime ABI slots when `proto_reservations` is empty.
    ///
    /// # Arguments
    ///
    /// * `proto_reservations` - Slice of [`crate::proto::TpuMemoryReservationProto`] descriptors.
    /// * `high_abi_start` - Physical start byte address of the high-HBM ABI window.
    /// * `high_abi_cap` - Byte capacity of the high-HBM ABI window.
    #[must_use]
    pub fn decode_hbm_reservations(
        proto_reservations: &[crate::proto::TpuMemoryReservationProto],
        high_abi_start: u64,
        high_abi_cap: u64,
    ) -> Vec<DecodedHbmReservationEntry> {
        let mut reservations = Vec::new();
        for mr in proto_reservations {
            for blk in &mr.blocks {
                let reservation_type = TpuMemoryReservationTypeProto::try_from(blk.r#type)
                    .unwrap_or(TpuMemoryReservationTypeProto::TpuMemoryReservationTypeUnknown);
                let w_off = u64::try_from(blk.word_offset.max(0)).unwrap_or(0);
                let w_cnt = u64::try_from(blk.word_count.max(1)).unwrap_or(1);
                let b_len = w_cnt.saturating_mul(4).min(high_abi_cap);
                let rel_off =
                    (w_off.saturating_mul(4)) % (high_abi_cap.saturating_sub(b_len).max(1));
                reservations.push(DecodedHbmReservationEntry {
                    reservation_type,
                    word_offset: w_off,
                    word_count: w_cnt,
                    physical_addr: PhysicalHbmAddr(high_abi_start + rel_off),
                    byte_len: b_len,
                });
            }
        }
        if reservations.is_empty() {
            for (slot_idx, rtype) in [
                TpuMemoryReservationTypeProto::TpuMemoryReservationTypeChipId,
                TpuMemoryReservationTypeProto::TpuMemoryReservationTypeCoreIndex,
                TpuMemoryReservationTypeProto::TpuMemoryReservationTypeHbmOffset,
                TpuMemoryReservationTypeProto::TpuMemoryReservationTypeHbmStackOffset,
            ]
            .into_iter()
            .enumerate()
            {
                let slot_u64 = u64::try_from(slot_idx).unwrap_or(0);
                reservations.push(DecodedHbmReservationEntry {
                    reservation_type: rtype,
                    word_offset: slot_u64 * 2,
                    word_count: 2,
                    physical_addr: PhysicalHbmAddr(high_abi_start + slot_u64 * 8),
                    byte_len: 8,
                });
            }
        }
        reservations
    }

    /// Constructs a [`PhysicalHbmPartitionMap`] directly from a runtime [`crate::config::TpuInitConfig`].
    ///
    /// # Arguments
    ///
    /// * `config` - Initialized [`crate::config::TpuInitConfig`].
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if partition bounds validation fails.
    pub fn from_init_config(config: &crate::config::TpuInitConfig) -> LibTpuResult<Self> {
        Self::for_chip(
            config.generation,
            config.megacore_enabled(),
            config.concurrent_program_hbm_stack_bytes(),
            16,
        )
    }

    /// Looks up the [`PhysicalHbmCorePartition`] serving `core_on_chip` (`0` in unified Megacore mode,
    /// `0` or `1` in `SplitDualCore` mode).
    ///
    /// # Arguments
    ///
    /// * `core_on_chip` - Logical core ordinal on the chip.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::InvalidArgument`] if `core_on_chip` exceeds `self.partitions.len()`.
    pub fn partition_for_core(&self, core_on_chip: u32) -> LibTpuResult<&PhysicalHbmCorePartition> {
        let idx = if self.addressing_mode == PhysicalHbmAddressingMode::SplitDualCore {
            usize::try_from(core_on_chip).unwrap_or(usize::MAX)
        } else {
            if core_on_chip > 0 {
                return Err(LibTpuError::InvalidArgument {
                    parameter: "core_on_chip",
                    reason: format!(
                        "core_on_chip ({core_on_chip}) must be 0 under {:?}",
                        self.addressing_mode
                    ),
                });
            }
            0
        };
        self.partitions
            .get(idx)
            .ok_or_else(|| LibTpuError::InvalidArgument {
                parameter: "core_on_chip",
                reason: format!(
                    "core_on_chip ({core_on_chip}) out of bounds for {} HBM partitions",
                    self.partitions.len()
                ),
            })
    }
}
