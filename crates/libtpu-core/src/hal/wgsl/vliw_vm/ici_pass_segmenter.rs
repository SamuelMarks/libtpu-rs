//! Pass-Segmented Multi-Chip `ICI` Collective Orchestration (`vliw_vm/ici_pass_segmenter.rs`).
//!
//! Scans raw `jfc`–`iwc` `IMEM` bitstreams for cross-chip `ICI` collective DMA bundles
//! (`dma_slot.collective_op >= 14`) and partitions `[0 .. num_bundles)` into pass-segmented
//! `VLIW VM Pass [0..k] -> Multi-Device ICI Torus Collective Pass -> VLIW VM Pass [k+1..N]`
//! GPU compute stages recorded into a **single** command buffer submission (`0` cross-workgroup
//! spin loops, `0` host readback stalls, `100%` W3C `WebGPU` forward-progress compliance).

use crate::compiler::isa::decode_hardware_or_legacy_imem_for_generation;
use crate::compiler::{InstructionAttrs, TpuInstructionBundle, TpuOpCode};
use crate::error::LibTpuResult;
use crate::proto::WgslComputeStageProto;
use crate::types::{
    CollectiveReductionOp, ElementType, Shape, TpuGeneration, WgpuAdapterFeatureMask,
    WgslWorkgroupVmemBytes,
};

use super::super::prelude_codecs::{WgslElementCodecSpec, resolve_wgsl_element_codec};
use super::super::sparsecore_ici_shader::lower_ici_collective_stage_with_codec;
use super::decoder_shader::generation_vliw_codec_params;
use super::executor_shader::{WgslRawVliwPassConfig, build_raw_vliw_vm_stage_wgsl};

/// Inter-pass multi-device `ICI` collective descriptor separating two raw VLIW VM pass segments (`WgslIciCollectivePass`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WgslIciCollectivePass {
    /// Zero-based bundle index in `IMEM` that triggered this cross-chip collective barrier.
    pub bundle_index: u32,
    /// Decoded collective [`TpuOpCode`] (`AllReduceSumF32`, `AllGather`, `ReduceScatter`, `AllToAll`, `CollectivePermute`).
    pub collective_opcode: TpuOpCode,
    /// Hardware `SyncFlag` ID signaled upon collective completion.
    pub sync_flag_id: u32,
    /// Source/destination architectural `VREG` tile slot exchanged across shards.
    pub vreg_slot: u32,
    /// Lowered multi-shard `WGSL` compute stage (`is_ici_collective_barrier = true`).
    pub stage_proto: WgslComputeStageProto,
}

/// Single compute pass in a pass-segmented raw VLIW + multi-chip `ICI` command schedule (`WgslVliwSegmentedPass`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WgslVliwSegmentedPass {
    /// `@workgroup_size(128, 1, 1)` raw VLIW VM pass executing `IMEM` bundles `[pc_bundle_start .. pc_bundle_end)`.
    VliwBundleRange {
        /// Inclusive starting bundle index in `IMEM`.
        pc_bundle_start: u32,
        /// Exclusive ending bundle index in `IMEM`.
        pc_bundle_end: u32,
        /// Whether this final segment also retires any attached `SparseCore` V2/V3 `sc_imem_words` stream.
        include_sparsecore_tail: bool,
        /// Lowered `@workgroup_size(128, 1, 1)` VM [`WgslComputeStageProto`].
        stage_proto: WgslComputeStageProto,
    },
    /// Multi-device `ICI` collective barrier pass binding all participating shard buffers.
    IciCollectiveBarrier(WgslIciCollectivePass),
}

/// Maps a raw `dma_slot.collective_op` byte (`>= 14`) into its corresponding [`TpuOpCode`].
///
/// # Arguments
///
/// * `raw_collective_op` - Raw collective DMA opcode byte from `AsyncDmaSlot`.
#[must_use]
pub const fn map_dma_collective_byte_to_opcode(raw_collective_op: u8) -> TpuOpCode {
    match raw_collective_op {
        43 => TpuOpCode::AllGather,
        44 => TpuOpCode::ReduceScatter,
        77 => TpuOpCode::CollectivePermute,
        78 => TpuOpCode::AllToAll,
        111 => TpuOpCode::CollectiveBroadcast,
        112 => TpuOpCode::RaggedAllToAll,
        _ => TpuOpCode::AllReduceSumF32,
    }
}

/// Partitions a raw binary `IMEM` (+ optional `SparseCore` `SC_IMEM`) stream into pass-segmented
/// [`WgslVliwSegmentedPass`] stages (`VLIW VM Pass -> ICI Collective Pass -> VLIW VM Pass`).
///
/// If `imem_bytes` contains corrupt magic, misaligned bytes, or bad `HighwayHash64` tags, this
/// function emits a single unsegmented `VliwBundleRange` pass covering the raw stream so that the
/// in-WGSL decoder executes and records the exact hardware [`crate::types::WgslVliwTrapCode`] on the GPU!
///
/// # Arguments
///
/// * `generation` - Target [`TpuGeneration`].
/// * `imem_bytes` - Raw `TensorCore` VLIW `IMEM` bitstream.
/// * `sc_imem_bytes` - Optional raw `SparseCore` V2/V3 `IMEM` bitstream.
/// * `num_shards` - Number of virtual TPU shards (`>= 1`).
/// * `tile_elements` - Default elements per `VREG` tile (`1024` for `[8, 128]`).
/// * `profiler_active` - Whether `32`-byte `HardwareTraceRingRecord` emission into `trace_ring` is active.
/// * `features` - Negotiated [`WgpuAdapterFeatureMask`].
/// * `digest_fn` - Deterministic 64-bit `Blake3` pipeline digest callback.
///
/// # Errors
///
/// Returns [`crate::error::LibTpuError`] only if an `ICI` collective stage fails `WGSL` emission.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub fn segment_raw_imem_into_wgsl_passes(
    generation: TpuGeneration,
    imem_bytes: &[u8],
    sc_imem_bytes: &[u8],
    num_shards: u32,
    tile_elements: u32,
    profiler_active: bool,
    features: WgpuAdapterFeatureMask,
    digest_fn: fn(&str, &str, WgpuAdapterFeatureMask) -> u64,
) -> LibTpuResult<(Vec<WgslVliwSegmentedPass>, WgslWorkgroupVmemBytes)> {
    if num_shards == 0 {
        return Err(crate::error::LibTpuError::wgsl_shader_lowering_error(
            "RawVliwBitstreamVm",
            "INVALID",
            0,
            String::from("num_shards must be >= 1 for WGSL VLIW pass segmentation"),
        ));
    }
    let (_, _, tc_bw, default_sc_bw) = generation_vliw_codec_params(generation);
    let sc_bw = if sc_imem_bytes.first().copied() == Some(0x52) {
        16_u32
    } else if sc_imem_bytes.first().copied() == Some(0x53) {
        24_u32
    } else {
        default_sc_bw
    };
    let imem_len_u32 = u32::try_from(imem_bytes.len()).unwrap_or(0);
    let sc_len_u32 = u32::try_from(sc_imem_bytes.len()).unwrap_or(0);

    // When `num_shards <= 1` or `imem_bytes` is corrupt/misaligned, emit a single GPU VM pass so
    // either single-chip execution runs without segmentation overhead or GPU trap detection fires in-shader.
    let decoded_opt = if num_shards > 1 && !imem_bytes.is_empty() && (imem_len_u32 % tc_bw == 0) {
        decode_hardware_or_legacy_imem_for_generation(generation, imem_bytes).ok()
    } else {
        None
    };

    let Some(bundles) = decoded_opt else {
        let est_bundles = imem_len_u32.div_ceil(tc_bw.max(1)).max(1);
        let (stage, vmem) = build_raw_vliw_vm_stage_wgsl(
            0,
            &WgslRawVliwPassConfig {
                generation,
                imem_byte_len: imem_len_u32,
                sc_imem_byte_len: sc_len_u32,
                sc_bundle_bytes: sc_bw,
                pc_bundle_start: 0,
                pc_bundle_end: est_bundles,
                include_sparsecore_tail: sc_len_u32 > 0,
                profiler_active,
                tile_words: tile_elements.max(128),
            },
            features,
            digest_fn,
        );
        return Ok((
            vec![WgslVliwSegmentedPass::VliwBundleRange {
                pc_bundle_start: 0,
                pc_bundle_end: est_bundles,
                include_sparsecore_tail: sc_len_u32 > 0,
                stage_proto: stage,
            }],
            vmem,
        ));
    };

    let total_bundles = u32::try_from(bundles.len()).unwrap_or(0);
    let mut passes: Vec<WgslVliwSegmentedPass> = Vec::new();
    let mut max_vmem = WgslWorkgroupVmemBytes(0);
    let mut seg_start = 0_u32;
    let mut stage_idx = 0_u32;

    for (idx, b) in bundles.iter().enumerate() {
        let b_u32 = u32::try_from(idx).unwrap_or(0);
        if b.dma_slot.collective_op >= 14 {
            // Emit preceding VLIW VM range `[seg_start .. b_u32]` (including the bundle's non-collective compute slots up to `b_u32 + 1` or before barrier).
            let range_end = b_u32.saturating_add(1);
            let is_final_bundle = range_end >= total_bundles;
            let (vm_stage, vm_vmem) = build_raw_vliw_vm_stage_wgsl(
                stage_idx,
                &WgslRawVliwPassConfig {
                    generation,
                    imem_byte_len: imem_len_u32,
                    sc_imem_byte_len: if is_final_bundle { sc_len_u32 } else { 0 },
                    sc_bundle_bytes: sc_bw,
                    pc_bundle_start: seg_start,
                    pc_bundle_end: range_end,
                    include_sparsecore_tail: is_final_bundle && sc_len_u32 > 0,
                    profiler_active,
                    tile_words: tile_elements.max(128),
                },
                features,
                digest_fn,
            );
            max_vmem = WgslWorkgroupVmemBytes(max_vmem.0.max(vm_vmem.0));
            passes.push(WgslVliwSegmentedPass::VliwBundleRange {
                pc_bundle_start: seg_start,
                pc_bundle_end: range_end,
                include_sparsecore_tail: is_final_bundle && sc_len_u32 > 0,
                stage_proto: vm_stage,
            });
            stage_idx = stage_idx.saturating_add(1);

            let coll_op = map_dma_collective_byte_to_opcode(b.dma_slot.collective_op);
            let et = ElementType::from_raw(i32::from(b.vector_slots[0].element_type))
                .unwrap_or(ElementType::F32);
            let ici_codec = resolve_wgsl_element_codec(et, 0).unwrap_or(WgslElementCodecSpec::F32);
            let vreg_slot = b.vector_slots[0].dst_vreg & 255;
            let tile_shape = Shape {
                element_type: ici_codec.element_type,
                dims: vec![i64::from(tile_elements.max(1))],
                dynamic_dims: vec![false],
                layout: crate::types::MemoryLayout::default_tpu_tiled(1),
            };
            let synth_bundle = TpuInstructionBundle {
                pc_offset: b_u32,
                opcode: coll_op,
                operand_slots: vec![usize::try_from(vreg_slot).unwrap_or(0)],
                output_slot: usize::try_from(vreg_slot).unwrap_or(0),
                sync_flag_id: b.dma_slot.sync_flag_id.max(1),
                attrs: InstructionAttrs {
                    reduce_op_kind: CollectiveReductionOp::Sum,
                    input_shapes: vec![tile_shape.clone()],
                    output_shape: Some(tile_shape),
                    ..InstructionAttrs::default()
                },
            };
            let (ici_stage, ici_vmem) = lower_ici_collective_stage_with_codec(
                stage_idx,
                &synth_bundle,
                ici_codec,
                num_shards,
                generation,
                features,
                digest_fn,
            );
            max_vmem = WgslWorkgroupVmemBytes(max_vmem.0.max(ici_vmem.0));
            passes.push(WgslVliwSegmentedPass::IciCollectiveBarrier(
                WgslIciCollectivePass {
                    bundle_index: b_u32,
                    collective_opcode: coll_op,
                    sync_flag_id: b.dma_slot.sync_flag_id.max(1),
                    vreg_slot,
                    stage_proto: ici_stage,
                },
            ));
            stage_idx = stage_idx.saturating_add(1);
            seg_start = range_end;
        }
    }

    if seg_start < total_bundles {
        let (tail_stage, tail_vmem) = build_raw_vliw_vm_stage_wgsl(
            stage_idx,
            &WgslRawVliwPassConfig {
                generation,
                imem_byte_len: imem_len_u32,
                sc_imem_byte_len: sc_len_u32,
                sc_bundle_bytes: sc_bw,
                pc_bundle_start: seg_start,
                pc_bundle_end: total_bundles.max(1),
                include_sparsecore_tail: sc_len_u32 > 0,
                profiler_active,
                tile_words: tile_elements.max(128),
            },
            features,
            digest_fn,
        );
        max_vmem = WgslWorkgroupVmemBytes(max_vmem.0.max(tail_vmem.0));
        passes.push(WgslVliwSegmentedPass::VliwBundleRange {
            pc_bundle_start: seg_start,
            pc_bundle_end: total_bundles.max(1),
            include_sparsecore_tail: sc_len_u32 > 0,
            stage_proto: tail_stage,
        });
    }

    Ok((passes, max_vmem))
}

#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    //! Unit tests for pass-segmented raw VLIW + multi-chip `ICI` collective schedules.
    use super::*;
    use crate::compiler::isa::{GenerationIsaCodec, GhostfishIsaCodec};
    use crate::compiler::llo::LloBundle;

    /// Deterministic pipeline digest helper.
    fn dummy_digest(src: &str, ep: &str, feat: WgpuAdapterFeatureMask) -> u64 {
        (src.len() as u64)
            .wrapping_add(ep.len() as u64)
            .wrapping_add(u64::from(feat.bits()))
    }

    #[test]
    fn segments_multi_chip_ici_collectives_and_preserves_corrupt_streams_for_gpu_traps() {
        assert_eq!(
            map_dma_collective_byte_to_opcode(14),
            TpuOpCode::AllReduceSumF32
        );
        assert_eq!(map_dma_collective_byte_to_opcode(43), TpuOpCode::AllGather);
        assert_eq!(
            map_dma_collective_byte_to_opcode(44),
            TpuOpCode::ReduceScatter
        );
        assert_eq!(
            map_dma_collective_byte_to_opcode(77),
            TpuOpCode::CollectivePermute
        );
        assert_eq!(map_dma_collective_byte_to_opcode(78), TpuOpCode::AllToAll);
        assert_eq!(
            map_dma_collective_byte_to_opcode(111),
            TpuOpCode::CollectiveBroadcast
        );
        assert_eq!(
            map_dma_collective_byte_to_opcode(112),
            TpuOpCode::RaggedAllToAll
        );

        assert!(
            segment_raw_imem_into_wgsl_passes(
                TpuGeneration::V6e,
                &[],
                &[],
                0,
                128,
                false,
                WgpuAdapterFeatureMask::empty(),
                dummy_digest,
            )
            .is_err()
        );
        assert!(
            segment_raw_imem_into_wgsl_passes(
                TpuGeneration::V6e,
                &[],
                &[0x52; 16],
                2,
                128,
                false,
                WgpuAdapterFeatureMask::empty(),
                dummy_digest,
            )
            .is_ok_and(|(passes, _)| passes.len() == 1)
        );
        assert!(
            segment_raw_imem_into_wgsl_passes(
                TpuGeneration::V6e,
                &[0x66; 10],
                &[0x53; 24],
                2,
                128,
                false,
                WgpuAdapterFeatureMask::empty(),
                dummy_digest,
            )
            .is_ok_and(|(passes, _)| passes.len() == 1)
        );

        let mut b0 = LloBundle::default();
        b0.vector_slots[0].opcode = 1;
        let mut b1_ici = LloBundle::default();
        b1_ici.dma_slot.dma_opcode = 14;
        b1_ici.dma_slot.collective_op = 14;
        b1_ici.dma_slot.sync_flag_id = 3;
        let mut b2 = LloBundle::default();
        b2.vector_slots[0].opcode = 3;

        let mut b_tail_ici = b1_ici;
        b_tail_ici.vector_slots[0].element_type = 1;
        let tail_ici_stream = GhostfishIsaCodec::encode_stream(&[b0, b_tail_ici]);
        assert!(
            segment_raw_imem_into_wgsl_passes(
                TpuGeneration::V6e,
                &tail_ici_stream,
                &[0x52; 16],
                2,
                128,
                false,
                WgpuAdapterFeatureMask::empty(),
                dummy_digest,
            )
            .is_ok_and(|(passes, _)| passes.len() == 2)
        );

        let stream = GhostfishIsaCodec::encode_stream(&[b0, b1_ici, b2]);
        let res = segment_raw_imem_into_wgsl_passes(
            TpuGeneration::V6e,
            &stream,
            &[],
            4,
            128,
            true,
            WgpuAdapterFeatureMask::empty(),
            dummy_digest,
        );
        assert!(res.is_ok_and(|(passes, vmem)| {
            passes.len() == 3
                && vmem.0 > 0
                && matches!(
                    passes.get(1),
                    Some(WgslVliwSegmentedPass::IciCollectiveBarrier(_))
                )
        }));

        // Corrupt stream on multi-shard still produces a single VM stage so the GPU trap fires in-shader
        let mut corrupt = stream;
        if let Some(b) = corrupt.get_mut(7) {
            *b ^= 0xFF;
        }
        let corrupt_res = segment_raw_imem_into_wgsl_passes(
            TpuGeneration::V6e,
            &corrupt,
            &[],
            4,
            128,
            false,
            WgpuAdapterFeatureMask::empty(),
            dummy_digest,
        );
        assert!(corrupt_res.is_ok_and(|(passes, _)| passes.len() == 1));
    }
}
