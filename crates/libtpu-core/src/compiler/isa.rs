//! Multi-generation `TensorCore` VLIW binary ISA codecs (`crates/libtpu-core/src/compiler/isa/`).
//!
//! Provides generation-exact binary encoders, decoders, `prost` protobuf lowerers, and disassemblers:
//! - [`JellyfishIsaCodec`] (`jfc`, Cloud TPU v2, `32` B / `256`-bit)
//! - [`DragonfishIsaCodec`] (`dfc`, Cloud TPU v3, `32` B / `256`-bit)
//! - [`PufferfishIsaCodec`] (`pfc`, Cloud TPU v4 & v4lite, `40` B / `320`-bit, `CMEM` & 3D ICI optical DMA)
//! - [`ViperfishIsaCodec`] (`vfc`, Cloud TPU v5e & v5p, `52` B / `416`-bit, native `INT8`/`FP8` MXU & stochastic rounding)
//! - [`GhostfishIsaCodec`] (`gfc`, Cloud TPU v6e Trillium, `64` B / `512`-bit, `256x256` MXU & `SparseCore` v2/v3 sync)
//! - [`IronwoodIsaCodec`] (`iwc`, Cloud TPU v7x Ironwood, `64` B / `512`-bit, `E8M0FNU`+`E2M1FN` microscaling & 192 GiB `HBM3e`)

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

pub mod codecs;
pub mod deepsea_lowering;
pub mod golden;
pub mod hardware_bitfields;
pub mod silicon_emitter;

pub use self::codecs::{
    DragonfishIsaCodec, GenerationIsaCodec, GhostfishIsaCodec, IronwoodIsaCodec,
    IronwoodMicroscalingDescriptor, IronwoodMxIsaSlotOp, JellyfishIsaCodec, PufferfishIsaCodec,
    PufferfishOpticalDmaDescriptor, ViperfishIsaCodec, ViperfishMxuMode,
    compute_bundle_highway_tag8, decode_bundle_for_generation, decode_canonical_64b_bundle,
    encode_bundle_for_generation, encode_canonical_64b_bundle, format_generation_bundle_line,
    generation_bundle_byte_width,
};
pub use self::deepsea_lowering::{
    DeepseaIsaFamily, DeepseaMxuPrecision, DeepseaProgramEnvelope, DeepseaScalarOp,
    decode_hardware_or_legacy_imem_for_generation, decode_imem_to_deepsea_program,
    decode_imem_to_ghostlite_program, decode_imem_to_ironwood_program,
    decode_imem_to_jellyfish_program, decode_imem_to_pufferfish_program,
    decode_imem_to_viperfish_program, disassemble_deepsea_imem, disassemble_deepsea_program,
    encode_deepsea_program_to_imem, encode_ghostlite_program_to_imem,
    encode_ironwood_program_to_imem, encode_jellyfish_program_to_imem,
    encode_pufferfish_program_to_imem, encode_viperfish_program_to_imem,
    lower_bundles_for_generation, lower_bundles_to_ghostlite_program,
    lower_bundles_to_ironwood_program, lower_bundles_to_jellyfish_program,
    lower_bundles_to_pufferfish_program, lower_bundles_to_viperfish_program,
    lower_llo_ir_to_deepsea_program, lower_llo_ir_to_deepsea_program_with_allocator,
    lower_pipelined_dma_sync_sequence, lower_scalar_loop_and_branch_sequence,
    lower_systolic_mxu_and_megacore_pipeline, lower_vmem_vpu_eup_xlu_sequence,
    recover_llo_bundles_from_deepsea_program,
};
pub use self::golden::{
    GoldenIsaParityReport, verify_all_golden_isa_bitstreams,
    verify_ironwood_mx_vliw_golden_roundtrips,
};
pub use self::hardware_bitfields::{
    DecodedJellyfishHbmChunk, decode_jellyfish_hbm_chunk, decode_pufferfish_hbm_chunk,
    encode_jellyfish_hbm_chunk, encode_pufferfish_hbm_chunk, read_bundle_bitfield,
    verify_official_imem_stream_roundtrip, write_bundle_bitfield,
};
pub use self::silicon_emitter::{
    DecodedSiliconBundle, DecodedSiliconProgram, PhysicalSiliconProgramArtifact,
    PxcBundleBuilder51, Silicon64Family, Silicon64Inst, Silicon64Slot, SiliconBundleBuilder64,
    SiliconDagSlotTable, SiliconGemmStageSpec, SiliconMxuPrecisionSchedule,
    decode_physical_silicon_imem, link_kernel_into_continuation_envelope,
    lower_general_program_dag, lower_silicon_gemm_stages,
    reencode_decoded_physical_silicon_imem, select_clamped_macro_tile,
};
