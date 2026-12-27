//! In-WGSL Raw Binary `DeepSea` VLIW (`jfc`–`iwc`) & `SparseCore` (`V2`/`V3`) Bitstream Interpreter (`hal/wgsl/vliw_vm.rs`).
//!
//! Organizes the `@workgroup_size(128, 1, 1)` GPU bitstream virtual machine across three focused submodules:
//! - [`decoder_shader`]: `vec2<u32>` 64-bit `HighwayHash64` tag verifier (`compute_bundle_highway_tag8` &
//!   `compute_sparsecore_tag8`) and decoders for all 6 `TensorCore` (`jfc`, `dfc`, `pfc`, `vfc`, `gfc`, `iwc`)
//!   and 2 `SparseCore` (`V2` `16` B, `V3` `24` B) binary formats.
//! - [`executor_shader`]: Cooperative 128-lane functional-unit execution engine (`S0/S1`, `V0/V1`, `X0`,
//!   `M0/M1`, `D0`, `SparseCore` `SCS`/`TAC`/`TEC`, `CMEM` `.rodata` descriptor table, and 32-byte
//!   `HardwareTraceRingRecord` emission to `trace_ring`).
//! - [`ici_pass_segmenter`]: Pass-segmented `VLIW VM Pass -> Multi-Device ICI Collective Pass -> VLIW VM Pass`
//!   command scheduler avoiding cross-workgroup spin loops.

pub mod decoder_shader;
pub mod executor_shader;
pub mod ici_pass_segmenter;

pub use self::decoder_shader::{
    WGSL_VLIW_VM_STATUS_WORDS, check_wgsl_vliw_vm_status, emit_wgsl_vliw_decoder_prelude,
    eval_wgsl_sparsecore_tag8_twin, eval_wgsl_u64_highway_tag8_twin, generation_vliw_codec_params,
};
pub use self::executor_shader::{
    WGSL_RAW_VLIW_VM_VMEM_BYTES, WgslCmemAttrRecord, WgslRawVliwPassConfig,
    build_raw_vliw_vm_stage_wgsl, encode_cmem_attr_descriptors_words,
};
pub use self::ici_pass_segmenter::{
    WgslIciCollectivePass, WgslVliwSegmentedPass, map_dma_collective_byte_to_opcode,
    segment_raw_imem_into_wgsl_passes,
};
