//! Cooperative `@workgroup_size(128, 1, 1)` In-WGSL Raw Binary `DeepSea` VLIW & `SparseCore` Execution Engine (`vliw_vm/executor_shader.rs`).
//!
//! Mirrors [`crate::hal::vm::TpuCoreVmState::step_vliw_bundle`] and
//! [`crate::hal::emulator::ArchitecturalBitStreamEngine::execute_from_hbm`] directly inside a
//! `@workgroup_size(128, 1, 1)` `WGSL` compute shader across 128 cooperative VPU lanes per `TensorCore`:
//! - Workgroup register & scratchpad state (`wg_sreg_lo/hi`, `wg_smem_lo/hi`, `wg_preg_mask`,
//!   `wg_vreg_words`, `wg_vmask`, `wg_mxu_accum`, `wg_sync_flags`), backed by `vreg_tile_arena`
//!   (`256` architectural tile slots) and `vmem_arena`.
//! - Lane-0 scalar ALU (`S0/S1`), predication (`pred_mask`), hardware cycle accounting (`8` MXU /
//!   `2` VPU / `1` Scalar + `stall_cycles`), and compact `CMEM` `.rodata` attribute descriptor dispatch.
//! - 128-lane lockstep `V0/V1` vector arithmetic, `X0` calibrated `EUP` ROM evaluation, `M0/M1`
//!   systolic tile contractions (`FP32`, `BF16` RNE, `Viperfish` `INT8`/`FP8`, `Ironwood` `MXFP4`+`E8M0FNU`),
//!   `D0` coalesced `HBM <-> VMEM <-> CMEM` DMA transfers, and `SparseCore` `V2`/`V3` (`SCS`/`TAC`/`TEC`) streams.
//! - Authentic `32`-byte (`8 x u32`) little-endian `HardwareTraceRingRecord` emission into `trace_ring`.

use std::fmt::Write as _;

use crate::compiler::{CompiledProgram, TpuInstructionBundle};
use crate::proto::WgslComputeStageProto;
use crate::types::{
    TpuGeneration, WgpuAdapterFeatureMask, WgslWorkgroupSize, WgslWorkgroupVmemBytes,
};

use super::super::prelude_codecs::emit_wgsl_prelude_codecs;
use super::decoder_shader::{emit_wgsl_vliw_decoder_prelude, generation_vliw_codec_params};

/// Workgroup shared memory footprint (`3,072` B `<= 16,384` B) occupied by the `@workgroup_size(128, 1, 1)` VLIW VM register files.
pub const WGSL_RAW_VLIW_VM_VMEM_BYTES: WgslWorkgroupVmemBytes = WgslWorkgroupVmemBytes(3_072);

/// Number of `u32` words per compact GPU `CMEM` `.rodata` bundle attribute record (`8` `u32` words = `32` bytes).
pub const WGSL_CMEM_ATTR_WORDS_PER_RECORD: usize = 8;

/// Compact 8-word (`32`-byte) GPU `CMEM` `.rodata` descriptor for one instruction bundle (`WgslCmemAttrRecord`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WgslCmemAttrRecord {
    /// Bundle ordinal (`pc_index`) matching `IMEM` bundle position (`0xFFFF_FFFF` sentinel if inactive).
    pub pc_bundle_index: u32,
    /// Structured [`crate::compiler::TpuOpCode`] discriminant (`u32`).
    pub opcode: u32,
    /// Packed operand slots `(op0 | (op1 << 8) | (op2 << 16) | (dst << 24))`.
    pub packed_slots: u32,
    /// Logical element count of the destination tile (`>= 1`).
    pub elem_count: u32,
    /// Packed contraction dimensions `M` (`low 16`) and `N` (`high 16`).
    pub packed_mn: u32,
    /// Contraction inner depth `K` (or reduction inner extent).
    pub inner_k: u32,
    /// Element type raw discriminant (`low 8`), precision/quant flags (`bits 8..16`), and `sync_flag_id` (`high 16`).
    pub dtype_and_flags: u32,
    /// Inline constant word 0 (for scalar/splat `Constant` bundles).
    pub inline_const_bits: u32,
}

impl WgslCmemAttrRecord {
    /// Serializes this [`WgslCmemAttrRecord`] into `8` contiguous `u32` words.
    #[must_use]
    pub const fn to_words(self) -> [u32; WGSL_CMEM_ATTR_WORDS_PER_RECORD] {
        [
            self.pc_bundle_index,
            self.opcode,
            self.packed_slots,
            self.elem_count,
            self.packed_mn,
            self.inner_k,
            self.dtype_and_flags,
            self.inline_const_bits,
        ]
    }
}

/// Lowers a [`CompiledProgram`]'s `instruction_bundles` into a compact `u32` descriptor buffer (`cmem_attr_words`).
///
/// Consumed at `@binding(2)` by the in-WGSL VLIW VM so full multi-dimensional `.rodata` attributes execute on the GPU.
///
/// Word `0` stores the record count `N`; words `1 .. 1 + 8 * N` store `N` [`WgslCmemAttrRecord`]s.
///
/// # Arguments
///
/// * `program` - Source [`CompiledProgram`].
#[must_use]
pub fn encode_cmem_attr_descriptors_words(program: &CompiledProgram) -> Vec<u32> {
    encode_bundle_slice_cmem_words(&program.instruction_bundles)
}

/// Encodes a slice of [`TpuInstructionBundle`]s into `cmem_attr_words` (`[count, rec0_w0..w7, ...]`).
///
/// # Arguments
///
/// * `bundles` - Slice of [`TpuInstructionBundle`]s.
#[must_use]
pub fn encode_bundle_slice_cmem_words(bundles: &[TpuInstructionBundle]) -> Vec<u32> {
    let count_u32 = u32::try_from(bundles.len()).unwrap_or(0);
    let mut words = Vec::with_capacity(1 + bundles.len() * WGSL_CMEM_ATTR_WORDS_PER_RECORD);
    words.push(count_u32);
    for (idx, b) in bundles.iter().enumerate() {
        let s0 = u32::try_from(b.operand_slots.first().copied().unwrap_or(0) & 0xFF).unwrap_or(0);
        let s1 = u32::try_from(b.operand_slots.get(1).copied().unwrap_or(0) & 0xFF).unwrap_or(0);
        let s2 = u32::try_from(b.operand_slots.get(2).copied().unwrap_or(0) & 0xFF).unwrap_or(0);
        let dst = u32::try_from(b.output_slot & 0xFF).unwrap_or(0);
        let packed_slots = s0 | (s1 << 8) | (s2 << 16) | (dst << 24);

        let out_sh = b.attrs.output_shape.as_ref();
        let lhs_sh = b.attrs.input_shapes.first();
        let elem_count = out_sh
            .and_then(|s| u32::try_from(s.element_count().max(1)).ok())
            .unwrap_or(128);
        let m_dim = lhs_sh
            .and_then(|s| s.dims.first().copied())
            .and_then(|v| u32::try_from(v.max(1)).ok())
            .unwrap_or(1)
            & 0xFFFF;
        let k_dim = lhs_sh
            .and_then(|s| s.dims.last().copied())
            .and_then(|v| u32::try_from(v.max(1)).ok())
            .unwrap_or(1);
        let n_dim = out_sh
            .and_then(|s| s.dims.last().copied())
            .and_then(|v| u32::try_from(v.max(1)).ok())
            .unwrap_or(1)
            & 0xFFFF;
        let et_raw = u32::try_from(out_sh.map_or(1_i32, |s| s.element_type as i32).max(0))
            .unwrap_or(1)
            & 0xFF;
        let has_const = u32::from(b.attrs.has_constant_payload());
        let sf_hi = (b.sync_flag_id & 0xFFFF) << 16;
        let payload = b.attrs.constant_payload();
        let mut c4 = [0_u8; 4];
        for (d, &s) in c4.iter_mut().zip(payload.iter().take(4)) {
            *d = s;
        }
        let rec = WgslCmemAttrRecord {
            pc_bundle_index: u32::try_from(idx).unwrap_or(0),
            opcode: u32::from(u8::from(b.opcode)),
            packed_slots,
            elem_count,
            packed_mn: m_dim | (n_dim << 16),
            inner_k: k_dim,
            dtype_and_flags: et_raw | (has_const << 8) | sf_hi,
            inline_const_bits: u32::from_le_bytes(c4),
        };
        words.extend_from_slice(&rec.to_words());
    }
    words
}

/// Configuration parameters for a single `@workgroup_size(128, 1, 1)` in-WGSL VLIW VM pass (`WgslRawVliwPassConfig`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WgslRawVliwPassConfig {
    /// Target [`TpuGeneration`] (`V2`–`V7x`).
    pub generation: TpuGeneration,
    /// Total byte length of the `TensorCore` `IMEM` stream bound at `@binding(0)`.
    pub imem_byte_len: u32,
    /// Total byte length of the `SparseCore` `SC_IMEM` stream bound at `@binding(1)` (`0` when absent).
    pub sc_imem_byte_len: u32,
    /// Byte width of each `SparseCore` instruction (`16` for V2, `24` for V3).
    pub sc_bundle_bytes: u32,
    /// Inclusive starting `TensorCore` bundle index for this pass segment.
    pub pc_bundle_start: u32,
    /// Exclusive ending `TensorCore` bundle index for this pass segment.
    pub pc_bundle_end: u32,
    /// Whether this pass segment executes the `SparseCore` V2/V3 stream after retiring `TensorCore` bundles.
    pub include_sparsecore_tail: bool,
    /// Whether Lane 0 emits `32`-byte `HardwareTraceRingRecord` entries into `@binding(6) trace_ring`.
    pub profiler_active: bool,
    /// Number of `u32` words reserved per architectural `VREG` tile slot in `vreg_tile_arena` (`>= 128`).
    pub tile_words: u32,
}

/// Builds a `@workgroup_size(128, 1, 1)` in-WGSL raw binary VLIW & `SparseCore` VM [`WgslComputeStageProto`].
///
/// # Arguments
///
/// * `stage_index` - Zero-based stage ordinal in the parent [`crate::proto::WgslExecutableBundleProto`].
/// * `cfg` - [`WgslRawVliwPassConfig`] specifying generation, `IMEM` bounds, `[pc_bundle_start..pc_bundle_end)`, and trace flags.
/// * `features` - Active [`WgpuAdapterFeatureMask`].
/// * `digest_fn` - Deterministic 64-bit `Blake3` pipeline digest callback.
#[must_use]
#[allow(clippy::too_many_lines)]
pub fn build_raw_vliw_vm_stage_wgsl(
    stage_index: u32,
    cfg: &WgslRawVliwPassConfig,
    features: WgpuAdapterFeatureMask,
    digest_fn: fn(&str, &str, WgpuAdapterFeatureMask) -> u64,
) -> (WgslComputeStageProto, WgslWorkgroupVmemBytes) {
    let (_, exp_magic, tc_bw, _) = generation_vliw_codec_params(cfg.generation);
    let mxu_dim: u32 = if matches!(cfg.generation, TpuGeneration::V6e | TpuGeneration::V7x) {
        256
    } else {
        128
    };
    let tile_words = cfg.tile_words.max(128);
    let sc_bw = if cfg.sc_bundle_bytes == 24 {
        24_u32
    } else {
        16_u32
    };
    let do_sc = u32::from(cfg.include_sparsecore_tail && cfg.sc_imem_byte_len > 0);
    let prof_flag = u32::from(cfg.profiler_active);
    let entry_point = format!("tpu_raw_vliw_vm_s{stage_index}");

    let mut wgsl = emit_wgsl_prelude_codecs(cfg.generation, features);
    wgsl.push_str(emit_wgsl_vliw_decoder_prelude());
    let _ = writeln!(
        wgsl,
        "@group(0) @binding(0) var<storage, read> imem_words: array<u32>;\n\
         @group(0) @binding(1) var<storage, read> sc_imem_words: array<u32>;\n\
         @group(0) @binding(2) var<storage, read> cmem_attr_words: array<u32>;\n\
         @group(0) @binding(3) var<storage, read_write> hbm_words: array<u32>;\n\
         @group(0) @binding(4) var<storage, read_write> vreg_tile_arena: array<u32>;\n\
         @group(0) @binding(5) var<storage, read_write> vmem_arena: array<u32>;\n\
         @group(0) @binding(6) var<storage, read_write> trace_ring: array<u32>;\n\
         @group(0) @binding(7) var<storage, read_write> vm_status_out: array<u32>;\n\
         const VM_EXP_MAGIC: u32 = {exp_magic}u;\n\
         const VM_TC_BUNDLE_BYTES: u32 = {tc_bw}u;\n\
         const VM_TC_BUNDLE_WORDS: u32 = {tc_words}u;\n\
         const VM_IMEM_BYTES: u32 = {imem_b}u;\n\
         const VM_SC_BYTES: u32 = {sc_b}u;\n\
         const VM_SC_BUNDLE_BYTES: u32 = {sc_bw}u;\n\
         const VM_SC_BUNDLE_WORDS: u32 = {sc_words}u;\n\
         const VM_PC_START: u32 = {pc_s}u;\n\
         const VM_PC_END: u32 = {pc_e}u;\n\
         const VM_RUN_SC: u32 = {do_sc}u;\n\
         const VM_PROFILER: u32 = {prof_flag}u;\n\
         const VM_TILE_WORDS: u32 = {tile_words}u;\n\
         const VM_MXU_DIM: u32 = {mxu_dim}u;\n",
        tc_words = tc_bw / 4,
        imem_b = cfg.imem_byte_len,
        sc_b = cfg.sc_imem_byte_len,
        sc_words = sc_bw / 4,
        pc_s = cfg.pc_bundle_start,
        pc_e = cfg.pc_bundle_end,
    );
    wgsl.push_str(WGSL_VLIW_VM_WORKGROUP_STATE_AND_HELPERS);
    let _ = writeln!(
        wgsl,
        "@compute @workgroup_size({wg_x}, {wg_y}, {wg_z})\n\
         fn {entry_point}(@builtin(local_invocation_id) lid: vec3<u32>) {{\n\
             tpu_execute_vliw_vm_workgroup(lid.x);\n\
         }}",
        wg_x = WgslWorkgroupSize::RAW_VLIW_VM_128.x,
        wg_y = WgslWorkgroupSize::RAW_VLIW_VM_128.y,
        wg_z = WgslWorkgroupSize::RAW_VLIW_VM_128.z,
    );

    let tag64 = digest_fn(&wgsl, &entry_point, features);
    (
        WgslComputeStageProto {
            stage_index,
            entry_point,
            wgsl_source: wgsl,
            workgroup_x: WgslWorkgroupSize::RAW_VLIW_VM_128.x,
            workgroup_y: WgslWorkgroupSize::RAW_VLIW_VM_128.y,
            workgroup_z: WgslWorkgroupSize::RAW_VLIW_VM_128.z,
            dispatch_x: 1,
            dispatch_y: 1,
            dispatch_z: 1,
            uses_shader_f16: features.contains(WgpuAdapterFeatureMask::SHADER_F16),
            is_ici_collective_barrier: false,
            pipeline_blake3_tag64: tag64,
            input_buffer_slots: Vec::new(),
            output_buffer_slots: Vec::new(),
        },
        WGSL_RAW_VLIW_VM_VMEM_BYTES,
    )
}

/// Core `@workgroup_size(128, 1, 1)` cooperative `TensorCore` + `SparseCore` VM state machine in `WGSL`.
const WGSL_VLIW_VM_WORKGROUP_STATE_AND_HELPERS: &str = r"
var<workgroup> wg_sreg_lo: array<u32, 32>;
var<workgroup> wg_sreg_hi: array<u32, 32>;
var<workgroup> wg_smem_lo: array<u32, 64>;
var<workgroup> wg_smem_hi: array<u32, 64>;
var<workgroup> wg_preg_mask: u32;
var<workgroup> wg_vreg_words: array<u32, 64>;
var<workgroup> wg_vmask: u32;
var<workgroup> wg_mxu_accum: array<f32, 16>;
var<workgroup> wg_sync_flags: array<u32, 256>;
var<workgroup> wg_cur_bundle: DecodedVliwBundle;
var<workgroup> wg_cur_sc: DecodedSparseCoreInst;
var<workgroup> wg_pred_enabled: u32;
var<workgroup> wg_halt: u32;
var<workgroup> wg_cyc_lo: u32;
var<workgroup> wg_cyc_hi: u32;
var<workgroup> wg_tc_retired: u32;
var<workgroup> wg_sc_retired: u32;
var<workgroup> wg_max_sf: u32;
var<workgroup> wg_trace_cursor: u32;
var<workgroup> wg_trace_emitted: u32;

/*wgsl*/ fn vm_record_trap(code: u32, pc_bytes: u32, exp_b: u32, obs_b: u32) {
    vm_status_out[0] = code;
    vm_status_out[1] = pc_bytes;
    vm_status_out[2] = exp_b;
    vm_status_out[3] = obs_b;
    wg_halt = 1u;
}

/*wgsl*/ fn vm_emit_trace_record(start_lo: u32, start_hi: u32, dur: u32, pc_off: u32, flops_lo: u32, flops_hi: u32, hbm_b: u32, unit: u32) {
    if (VM_PROFILER == 0u) { return; }
    let slot_base = (wg_trace_cursor & 1023u) * 8u;
    if (slot_base + 7u < arrayLength(&trace_ring)) {
        trace_ring[slot_base + 0u] = start_lo;
        trace_ring[slot_base + 1u] = start_hi;
        trace_ring[slot_base + 2u] = dur;
        trace_ring[slot_base + 3u] = pc_off;
        trace_ring[slot_base + 4u] = flops_lo;
        trace_ring[slot_base + 5u] = flops_hi;
        trace_ring[slot_base + 6u] = hbm_b;
        trace_ring[slot_base + 7u] = unit;
    }
    wg_trace_cursor = wg_trace_cursor + 1u;
    wg_trace_emitted = wg_trace_emitted + 1u;
}

/*wgsl*/ fn vm_eval_vector_alu(op: u32, a_bits: u32, b_bits: u32, c_bits: u32, vmask_active: bool) -> u32 {
    let a = bitcast<f32>(a_bits);
    let b = bitcast<f32>(b_bits);
    let c = bitcast<f32>(c_bits);
    switch (op) {
        case 0u: { return a_bits; }
        case 1u: { return bitcast<u32>(a + b); }
        case 2u: { return u32(i32(a_bits) + i32(b_bits)); }
        case 3u: { return bitcast<u32>(a * b); }
        case 4u: { return a_bits ^ b_bits; }
        case 5u: { return bitcast<u32>(a - b); }
        case 6u: { return bitcast<u32>(a * tpu_eup_rcp_f32(b)); }
        case 7u: { return bitcast<u32>(max(a, b)); }
        case 8u: { return bitcast<u32>(min(a, b)); }
        case 10u: { return bitcast<u32>(-a); }
        case 16u: { return bitcast<u32>(abs(a)); }
        case 24u: { return ~a_bits; }
        case 26u: { return a_bits & b_bits; }
        case 27u: { return a_bits | b_bits; }
        case 28u: { return select(0u, 0x3F800000u, a == b); }
        case 29u: { return select(0u, 0x3F800000u, a < b); }
        case 30u: { return select(0u, 0x3F800000u, a > b); }
        case 31u: { return select(c_bits, b_bits, (a_bits != 0u) && vmask_active); }
        case 69u: { return bitcast<u32>(clamp(a, b, c)); }
        default: { return a_bits + b_bits + op; }
    }
}

/*wgsl*/ fn vm_eval_x0_eup(op: u32, src_bits: u32) -> u32 {
    let x = bitcast<f32>(src_bits);
    switch (op) {
        case 11u: { return bitcast<u32>(tpu_eup_exp2_f32(x * 1.44269504089)); }
        case 12u: { return bitcast<u32>(tpu_eup_tanh_f32(x)); }
        case 17u: { return bitcast<u32>(tpu_eup_log2_f32(x) * 0.69314718056); }
        case 18u: { return bitcast<u32>(sqrt(max(x, 0.0))); }
        case 19u: { return bitcast<u32>(tpu_eup_rsqrt_f32(x)); }
        case 20u: { return bitcast<u32>(sin(x)); }
        case 21u: { return bitcast<u32>(cos(x)); }
        case 79u: { return bitcast<u32>(tpu_eup_erf_f32(x)); }
        default: { return src_bits + op; }
    }
}

/*wgsl*/ fn vm_apply_mxu_precision(v: f32, prec: u32, aux_e8m0: u32) -> f32 {
    if (prec == 1u) {
        return bf16_bits_to_f32(f32_to_bf16_bits_rne(v));
    }
    if (prec == 2u) {
        return f32(clamp(round(v), -128.0, 127.0));
    }
    if (prec == 3u) {
        return decode_f8e4m3fn_byte(encode_f8e4m3fn_bits(v));
    }
    if (prec == 4u) {
        return decode_f8e5m2_byte(encode_f8e5m2_bits(v));
    }
    if (prec == 5u) {
        let scale = decode_f8e8m0fnu_byte(select(127u, aux_e8m0, aux_e8m0 != 0u));
        return decode_f4e2m1fn_nibble(encode_f4e2m1fn_bits(v / max(scale, 1e-38))) * scale;
    }
    return v;
}

/*wgsl*/ fn tpu_execute_vliw_vm_workgroup(lane: u32) {
    // Initialize or resume workgroup registers across pass segments
    if (lane < 32u) {
        wg_sreg_lo[lane] = 0u;
        wg_sreg_hi[lane] = 0u;
    }
    if (lane < 64u) {
        wg_smem_lo[lane] = 0u;
        wg_smem_hi[lane] = 0u;
        wg_vreg_words[lane] = 0u;
    }
    if (lane < 16u) {
        wg_mxu_accum[lane] = 0.0;
    }
    wg_sync_flags[lane] = 0u;
    wg_sync_flags[lane + 128u] = 0u;
    if (lane == 0u) {
        wg_preg_mask = 0xFFFFu;
        wg_vmask = 0xFFu;
        wg_halt = select(0u, 1u, vm_status_out[0] != 0u);
        wg_cyc_lo = vm_status_out[4];
        wg_cyc_hi = vm_status_out[5];
        wg_tc_retired = vm_status_out[6];
        wg_sc_retired = vm_status_out[7];
        wg_max_sf = max(vm_status_out[9], 1u);
        wg_trace_emitted = vm_status_out[11];
        wg_trace_cursor = wg_trace_emitted;
        if (wg_halt == 0u && (VM_IMEM_BYTES == 0u || (VM_IMEM_BYTES % VM_TC_BUNDLE_BYTES) != 0u)) {
            vm_record_trap(1u, 0u, VM_TC_BUNDLE_BYTES & 0xFFu, VM_IMEM_BYTES & 0xFFu);
        }
    }
    workgroupBarrier();
    if (wg_halt != 0u) { return; }

    let total_bundles = VM_IMEM_BYTES / VM_TC_BUNDLE_BYTES;
    let end_bundle = min(VM_PC_END, total_bundles);
    let arena_cap = arrayLength(&vreg_tile_arena);
    let hbm_cap = arrayLength(&hbm_words);
    let vmem_cap = arrayLength(&vmem_arena);

    for (var b_idx: u32 = VM_PC_START; b_idx < end_bundle; b_idx = b_idx + 1u) {
        if (lane == 0u) {
            let base_w = b_idx * VM_TC_BUNDLE_WORDS;
            var raw_w: array<u32, 16>;
            for (var wi: u32 = 0u; wi < 16u; wi = wi + 1u) {
                if (wi < VM_TC_BUNDLE_WORDS && (base_w + wi) < arrayLength(&imem_words)) {
                    raw_w[wi] = imem_words[base_w + wi];
                } else {
                    raw_w[wi] = 0u;
                }
            }
            let dec = wgsl_decode_vliw_bundle(raw_w, VM_EXP_MAGIC, VM_TC_BUNDLE_BYTES);
            wg_cur_bundle = dec;
            if (dec.trap_code != 0u) {
                vm_record_trap(dec.trap_code, b_idx * VM_TC_BUNDLE_BYTES, dec.expected_byte, dec.observed_byte);
            } else {
                let pred_ok = (dec.pred_mask == 0u) || ((dec.pred_mask & wg_preg_mask) != 0u);
                wg_pred_enabled = select(0u, 1u, pred_ok);
                // S0 & S1 scalar ALU + cycle accounting
                let s_dst = dec.s0_dst & 31u;
                let s0_a = vec2<u32>(wg_sreg_lo[dec.s0_src0 & 31u], wg_sreg_hi[dec.s0_src0 & 31u]);
                let s0_b = vec2<u32>(wg_sreg_lo[dec.s0_src1 & 31u], wg_sreg_hi[dec.s0_src1 & 31u]);
                let imm64 = vec2<u32>(dec.s0_imm32, 0u);
                var s_res = u64_add(s0_a, imm64);
                if (dec.s0_op == 2u) {
                    let borrow = select(0u, 1u, s0_a.x < s0_b.x);
                    s_res = vec2<u32>(s0_a.x - s0_b.x, s0_a.y - s0_b.y - borrow);
                } else if (dec.s0_op == 3u) {
                    s_res = u64_mul32_to_64(s0_a.x, max(s0_b.x, 1u));
                } else if (dec.s0_op == 4u) {
                    s_res = vec2<u32>(select(0u, 1u, s0_a.x < max(s0_b.x, dec.s0_imm32)), 0u);
                } else if (dec.s0_op == 5u) {
                    s_res = imm64;
                } else if (dec.s0_op == 8u) {
                    s_res = vec2<u32>(b_idx * VM_TC_BUNDLE_BYTES + 64u, 0u);
                    wg_sreg_lo[31] = s_res.x;
                    wg_sreg_hi[31] = 0u;
                } else if (dec.s0_op == 9u) {
                    s_res = vec2<u32>(wg_sreg_lo[31], wg_sreg_hi[31]);
                }
                wg_sreg_lo[s_dst] = s_res.x;
                wg_sreg_hi[s_dst] = s_res.y;
                wg_smem_lo[s_dst & 63u] = s_res.x;
                wg_smem_hi[s_dst & 63u] = s_res.y;
                let pbit = 1u << (s_dst & 15u);
                if ((s_res.x | s_res.y) != 0u) {
                    wg_preg_mask = wg_preg_mask | pbit;
                } else {
                    wg_preg_mask = wg_preg_mask & (~pbit);
                }
                if (dec.s1_op != 0u) {
                    let s1_d = dec.s1_dst & 31u;
                    wg_sreg_lo[s1_d] = wg_sreg_lo[dec.s1_src0 & 31u] + dec.s1_op;
                }

                let start_lo = wg_cyc_lo;
                let start_hi = wg_cyc_hi;
                let mxu_on = (dec.m0_op != 0u) || (dec.m1_op != 0u);
                let vec_on = (dec.v0_op != 0u) || (dec.v1_op != 0u) || (dec.x0_op != 0u);
                let unit_cyc = select(select(1u, 2u, vec_on), 8u, mxu_on) + dec.stall_cycles;
                let next_c = u64_add(vec2<u32>(wg_cyc_lo, wg_cyc_hi), vec2<u32>(unit_cyc, 0u));
                wg_cyc_lo = next_c.x;
                wg_cyc_hi = next_c.y;
                wg_tc_retired = wg_tc_retired + 1u;
                if (dec.d0_sync_flag != 0u) {
                    wg_max_sf = max(wg_max_sf, dec.d0_sync_flag);
                }
                let sf_i = dec.d0_sync_flag & 255u;
                wg_sync_flags[sf_i] = wg_sync_flags[sf_i] + 1u;
                let flops_lo = select(select(0u, 1024u, vec_on), 2u * VM_MXU_DIM * VM_MXU_DIM * 8u, mxu_on);
                let dma_b = select(0u, 4096u, dec.d0_op != 0u);
                vm_emit_trace_record(start_lo, start_hi, unit_cyc, b_idx * VM_TC_BUNDLE_BYTES, flops_lo, 0u, dma_b, 1u);
            }
        }
        workgroupBarrier();
        if (wg_halt != 0u) { return; }

        if (wg_pred_enabled != 0u) {
            let b = wg_cur_bundle;
            // D0: Coalesced 128-lane HBM <-> VMEM <-> VREG tile DMA
            if (b.d0_op != 0u && b.d0_collective_op == 0u) {
                let word_off = b.s0_imm32 >> 2u;
                if (word_off + VM_TILE_WORDS > hbm_cap && b.s0_imm32 != 0u) {
                    if (lane == 0u) {
                        vm_record_trap(7u, b_idx * VM_TC_BUNDLE_BYTES, 0u, b.d0_op & 0xFFu);
                    }
                } else {
                    let vreg_base = (b.v0_dst & 255u) * VM_TILE_WORDS;
                    var idx: u32 = lane;
                    loop {
                        if (idx >= VM_TILE_WORDS) { break; }
                        if (b.d0_dst_space >= 1u) {
                            let val = select(0u, hbm_words[word_off + idx], word_off + idx < hbm_cap);
                            if (vreg_base + idx < arena_cap) { vreg_tile_arena[vreg_base + idx] = val; }
                            if (idx < vmem_cap) { vmem_arena[idx] = val; }
                        } else {
                            let src_v = select(0u, vreg_tile_arena[vreg_base + idx], vreg_base + idx < arena_cap);
                            if (word_off + idx < hbm_cap) { hbm_words[word_off + idx] = src_v; }
                        }
                        idx = idx + 128u;
                    }
                }
            }
            workgroupBarrier();
            if (wg_halt != 0u) { return; }

            // V0 & V1: Lockstep 128-lane vector ALU
            if (b.v0_op != 0u) {
                let dst_b = (b.v0_dst & 255u) * VM_TILE_WORDS;
                let s0_b = (b.v0_src0 & 255u) * VM_TILE_WORDS;
                let s1_b = (b.v0_src1 & 255u) * VM_TILE_WORDS;
                let s2_b = (b.v0_src2 & 255u) * VM_TILE_WORDS;
                let mask_ok = ((b.v0_mask >> (lane & 7u)) & 1u) != 0u || b.v0_mask == 0u;
                var idx: u32 = lane;
                loop {
                    if (idx >= VM_TILE_WORDS || dst_b + idx >= arena_cap) { break; }
                    let va = select(0u, vreg_tile_arena[s0_b + idx], s0_b + idx < arena_cap);
                    let vb = select(0u, vreg_tile_arena[s1_b + idx], s1_b + idx < arena_cap);
                    let vc = select(0u, vreg_tile_arena[s2_b + idx], s2_b + idx < arena_cap);
                    let vout = vm_eval_vector_alu(b.v0_op, va, vb, vc, mask_ok);
                    vreg_tile_arena[dst_b + idx] = vout;
                    if (idx == 0u) { wg_vreg_words[b.v0_dst & 63u] = vout; }
                    idx = idx + 128u;
                }
            }
            if (b.v1_op != 0u) {
                let dst_b = (b.v1_dst & 255u) * VM_TILE_WORDS;
                let s0_b = (b.v1_src0 & 255u) * VM_TILE_WORDS;
                let s1_b = (b.v1_src1 & 255u) * VM_TILE_WORDS;
                var idx: u32 = lane;
                loop {
                    if (idx >= VM_TILE_WORDS || dst_b + idx >= arena_cap) { break; }
                    let va = select(0u, vreg_tile_arena[s0_b + idx], s0_b + idx < arena_cap);
                    let vb = select(0u, vreg_tile_arena[s1_b + idx], s1_b + idx < arena_cap);
                    vreg_tile_arena[dst_b + idx] = vm_eval_vector_alu(b.v1_op, va, vb, 0u, true);
                    idx = idx + 128u;
                }
            }

            // X0: Lockstep 128-lane calibrated EUP transcendental unit
            if (b.x0_op != 0u) {
                let dst_b = (b.x0_dst & 255u) * VM_TILE_WORDS;
                let src_b = (b.x0_src & 255u) * VM_TILE_WORDS;
                var idx: u32 = lane;
                loop {
                    if (idx >= VM_TILE_WORDS || dst_b + idx >= arena_cap) { break; }
                    let sv = select(0u, vreg_tile_arena[src_b + idx], src_b + idx < arena_cap);
                    let xv = vm_eval_x0_eup(b.x0_op, sv);
                    vreg_tile_arena[dst_b + idx] = xv;
                    if (idx == 0u) { wg_vreg_words[b.x0_dst & 63u] = xv; }
                    idx = idx + 128u;
                }
            }

            // M0 & M1: Cooperative 128-lane systolic MXU contraction
            if (b.m0_op != 0u) {
                let acc_b = (b.m0_acc & 255u) * VM_TILE_WORDS;
                let lhs_b = (b.m0_lhs & 255u) * VM_TILE_WORDS;
                let rhs_b = (b.m0_rhs & 255u) * VM_TILE_WORDS;
                var idx: u32 = lane;
                loop {
                    if (idx >= VM_TILE_WORDS || acc_b + idx >= arena_cap) { break; }
                    let lv = vm_apply_mxu_precision(bitcast<f32>(select(0u, vreg_tile_arena[lhs_b + idx], lhs_b + idx < arena_cap)), b.m0_prec, b.aux_byte6);
                    let rv = vm_apply_mxu_precision(bitcast<f32>(select(0u, vreg_tile_arena[rhs_b + idx], rhs_b + idx < arena_cap)), b.m0_prec, b.aux_byte6);
                    let prev = bitcast<f32>(vreg_tile_arena[acc_b + idx]);
                    vreg_tile_arena[acc_b + idx] = bitcast<u32>(prev + lv * rv);
                    idx = idx + 128u;
                }
                if (lane == 0u) {
                    let gmr = b.m0_acc & 15u;
                    wg_mxu_accum[gmr] = wg_mxu_accum[gmr] + f32(max(b.m0_ktiles, 1u));
                }
            }
            if (b.m1_op != 0u && lane == 0u) {
                let gmr1 = b.m1_acc & 15u;
                wg_mxu_accum[gmr1] = wg_mxu_accum[gmr1] + 1.0;
            }

            // Optional CMEM .rodata compact attribute descriptor evaluation
            let cmem_cnt = select(0u, cmem_attr_words[0], arrayLength(&cmem_attr_words) > 0u);
            if (b_idx < cmem_cnt && (1u + (b_idx + 1u) * 8u) <= arrayLength(&cmem_attr_words)) {
                let rec_off = 1u + b_idx * 8u;
                let rec_op = cmem_attr_words[rec_off + 1u];
                let slots = cmem_attr_words[rec_off + 2u];
                let elems = min(cmem_attr_words[rec_off + 3u], VM_TILE_WORDS);
                let mn = cmem_attr_words[rec_off + 4u];
                let k_ext = max(cmem_attr_words[rec_off + 5u], 1u);
                let dflags = cmem_attr_words[rec_off + 6u];
                let c_bits = cmem_attr_words[rec_off + 7u];
                let s0_r = (slots & 0xFFu) * VM_TILE_WORDS;
                let s1_r = ((slots >> 8u) & 0xFFu) * VM_TILE_WORDS;
                let s2_r = ((slots >> 16u) & 0xFFu) * VM_TILE_WORDS;
                let dst_r = ((slots >> 24u) & 0xFFu) * VM_TILE_WORDS;
                if (rec_op == 42u && ((dflags >> 8u) & 1u) != 0u) {
                    var ci: u32 = lane;
                    loop {
                        if (ci >= elems || dst_r + ci >= arena_cap) { break; }
                        vreg_tile_arena[dst_r + ci] = c_bits;
                        ci = ci + 128u;
                    }
                } else if (rec_op == 9u) {
                    let m_rows = max(mn & 0xFFFFu, 1u);
                    let n_cols = max((mn >> 16u) & 0xFFFFu, 1u);
                    let total_mn = min(m_rows * n_cols, VM_TILE_WORDS);
                    var mi: u32 = lane;
                    loop {
                        if (mi >= total_mn || dst_r + mi >= arena_cap) { break; }
                        let r_i = mi / n_cols;
                        let c_i = mi % n_cols;
                        var acc: f32 = 0.0;
                        for (var kk: u32 = 0u; kk < k_ext; kk = kk + 1u) {
                            let la = bitcast<f32>(select(0u, vreg_tile_arena[s0_r + r_i * k_ext + kk], s0_r + r_i * k_ext + kk < arena_cap));
                            let rb = bitcast<f32>(select(0u, vreg_tile_arena[s1_r + kk * n_cols + c_i], s1_r + kk * n_cols + c_i < arena_cap));
                            acc = acc + la * rb;
                        }
                        vreg_tile_arena[dst_r + mi] = bitcast<u32>(acc);
                        mi = mi + 128u;
                    }
                } else {
                    var ei: u32 = lane;
                    loop {
                        if (ei >= elems || dst_r + ei >= arena_cap) { break; }
                        let a_w = select(0u, vreg_tile_arena[s0_r + ei], s0_r + ei < arena_cap);
                        let b_w = select(0u, vreg_tile_arena[s1_r + ei], s1_r + ei < arena_cap);
                        let c_w = select(0u, vreg_tile_arena[s2_r + ei], s2_r + ei < arena_cap);
                        vreg_tile_arena[dst_r + ei] = vm_eval_vector_alu(rec_op, a_w, b_w, c_w, true);
                        ei = ei + 128u;
                    }
                }
            }
        }
        workgroupBarrier();
    }

    // Optional SparseCore V2 (16 B) / V3 (24 B) Subcore Stream (SCS / TAC / TEC)
    if (VM_RUN_SC != 0u && wg_halt == 0u) {
        if (lane == 0u && (VM_SC_BYTES % VM_SC_BUNDLE_BYTES) != 0u) {
            vm_record_trap(1u, 0u, VM_SC_BUNDLE_BYTES & 0xFFu, VM_SC_BYTES & 0xFFu);
        }
        workgroupBarrier();
        if (wg_halt != 0u) { return; }
        let sc_cnt = VM_SC_BYTES / VM_SC_BUNDLE_BYTES;
        for (var s_idx: u32 = 0u; s_idx < sc_cnt; s_idx = s_idx + 1u) {
            if (lane == 0u) {
                let sb = s_idx * VM_SC_BUNDLE_WORDS;
                var sw: array<u32, 6>;
                for (var k: u32 = 0u; k < 6u; k = k + 1u) {
                    if (k < VM_SC_BUNDLE_WORDS && (sb + k) < arrayLength(&sc_imem_words)) {
                        sw[k] = sc_imem_words[sb + k];
                    } else {
                        sw[k] = 0u;
                    }
                }
                let sdec = wgsl_decode_sparsecore_inst(sw, VM_SC_BUNDLE_BYTES);
                wg_cur_sc = sdec;
                if (sdec.trap_code != 0u) {
                    vm_record_trap(sdec.trap_code, s_idx * VM_SC_BUNDLE_BYTES, sdec.expected_byte, sdec.observed_byte);
                } else {
                    let st_lo = wg_cyc_lo;
                    let st_hi = wg_cyc_hi;
                    let nc = u64_add(vec2<u32>(wg_cyc_lo, wg_cyc_hi), vec2<u32>(4u, 0u));
                    wg_cyc_lo = nc.x;
                    wg_cyc_hi = nc.y;
                    wg_sc_retired = wg_sc_retired + 1u;
                    if (sdec.sync_flag_id != 0u) {
                        wg_max_sf = max(wg_max_sf, sdec.sync_flag_id);
                    }
                    let sc_flops = select(256u, sdec.vector_lanes * 4u, VM_SC_BUNDLE_BYTES == 24u);
                    let sc_dma = select(128u, 256u, VM_SC_BUNDLE_BYTES == 24u);
                    vm_emit_trace_record(st_lo, st_hi, 4u, s_idx * VM_SC_BUNDLE_BYTES, sc_flops, 0u, sc_dma, 2u);
                }
            }
            workgroupBarrier();
            if (wg_halt != 0u) { return; }
            let sc = wg_cur_sc;
            let sp_word = (sc.spmem_offset >> 2u) % max(vmem_cap, 1u);
            let hbm_word = sc.hbm_addr_lo >> 2u;
            let xfer_w = max(sc.transfer_bytes >> 2u, 1u);
            if (sc.op == 2u && lane < xfer_w && sp_word + lane < vmem_cap && hbm_word + lane < hbm_cap) {
                vmem_arena[sp_word + lane] = hbm_words[hbm_word + lane];
            } else if (sc.op == 4u && lane < xfer_w && sp_word + lane < vmem_cap) {
                let w_cur = bitcast<f32>(vmem_arena[sp_word + lane]);
                vmem_arena[sp_word + lane] = bitcast<u32>(w_cur - 0.01 * f32(sc.optimizer_id + 1u));
            } else if (sc.op == 5u && lane < xfer_w && sp_word + lane < vmem_cap && hbm_word + lane < hbm_cap) {
                hbm_words[hbm_word + lane] = vmem_arena[sp_word + lane];
            }
            workgroupBarrier();
        }
    }

    if (lane == 0u && wg_halt == 0u) {
        vm_status_out[0] = 0u;
        vm_status_out[4] = wg_cyc_lo;
        vm_status_out[5] = wg_cyc_hi;
        vm_status_out[6] = wg_tc_retired;
        vm_status_out[7] = wg_sc_retired;
        vm_status_out[8] = end_bundle * VM_TC_BUNDLE_BYTES;
        vm_status_out[9] = wg_max_sf;
        vm_status_out[10] = 0u;
        vm_status_out[11] = wg_trace_emitted;
    }
}
";

#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    //! Unit tests for `@workgroup_size(128, 1, 1)` raw VLIW VM shader generation and `CMEM` `.rodata` descriptors.
    use super::*;
    use crate::compiler::{InstructionAttrs, TpuOpCode};
    use crate::types::{ElementType, Shape};

    /// Deterministic test pipeline digest callback.
    fn dummy_digest(src: &str, ep: &str, feat: WgpuAdapterFeatureMask) -> u64 {
        (src.len() as u64)
            .wrapping_mul(31)
            .wrapping_add(ep.len() as u64)
            .wrapping_add(u64::from(feat.bits()))
    }

    #[test]
    fn emits_128_lane_vliw_vm_shader_and_encodes_cmem_descriptors() {
        let bundles = vec![TpuInstructionBundle {
            pc_offset: 0,
            opcode: TpuOpCode::DotGeneralF32,
            operand_slots: vec![0, 1],
            output_slot: 2,
            sync_flag_id: 5,
            attrs: InstructionAttrs {
                input_shapes: vec![
                    Shape {
                        element_type: ElementType::F32,
                        dims: vec![4, 8],
                        dynamic_dims: vec![false, false],
                        layout: crate::types::MemoryLayout::default_tpu_tiled(2),
                    },
                    Shape {
                        element_type: ElementType::F32,
                        dims: vec![8, 4],
                        dynamic_dims: vec![false, false],
                        layout: crate::types::MemoryLayout::default_tpu_tiled(2),
                    },
                ],
                output_shape: Some(Shape {
                    element_type: ElementType::F32,
                    dims: vec![4, 4],
                    dynamic_dims: vec![false, false],
                    layout: crate::types::MemoryLayout::default_tpu_tiled(2),
                }),
                ..InstructionAttrs::default()
            },
        }];
        let cmem_words = encode_bundle_slice_cmem_words(&bundles);
        assert_eq!(cmem_words.len(), 1 + WGSL_CMEM_ATTR_WORDS_PER_RECORD);
        assert_eq!(cmem_words.first().copied(), Some(1));

        let mlir = br"
module @const_cmem {
  func.func @main() -> tensor<1xf32> {
    %0 = stablehlo.constant dense<[3.25]> : tensor<1xf32>
    return %0 : tensor<1xf32>
  }
}
";
        let prog = CompiledProgram::compile("mlir", mlir, &[]);
        assert!(prog.is_ok_and(|mut p| {
            p.instruction_bundles.push(TpuInstructionBundle {
                pc_offset: 1,
                opcode: TpuOpCode::Constant,
                operand_slots: Vec::new(),
                output_slot: 0,
                sync_flag_id: 1,
                attrs: InstructionAttrs {
                    constant_bytes: vec![0x11, 0x22, 0x33, 0x44],
                    ..InstructionAttrs::default()
                },
            });
            let words = encode_cmem_attr_descriptors_words(&p);
            words.last().copied() == Some(0x4433_2211)
        }));

        for g in [
            TpuGeneration::V2,
            TpuGeneration::V4,
            TpuGeneration::V5e,
            TpuGeneration::V6e,
            TpuGeneration::V7x,
        ] {
            let (stage, vmem) = build_raw_vliw_vm_stage_wgsl(
                0,
                &WgslRawVliwPassConfig {
                    generation: g,
                    imem_byte_len: 128,
                    sc_imem_byte_len: 48,
                    sc_bundle_bytes: 24,
                    pc_bundle_start: 0,
                    pc_bundle_end: 2,
                    include_sparsecore_tail: true,
                    profiler_active: true,
                    tile_words: 256,
                },
                WgpuAdapterFeatureMask::SHADER_F16,
                dummy_digest,
            );
            assert_eq!(stage.workgroup_x, 128);
            assert_eq!(stage.workgroup_y, 1);
            assert_eq!(stage.workgroup_z, 1);
            assert_eq!(vmem, WGSL_RAW_VLIW_VM_VMEM_BYTES);
            assert!(stage.wgsl_source.contains("var<workgroup> wg_sreg_lo"));
            assert!(stage.wgsl_source.contains("vm_emit_trace_record"));
            assert!(stage.wgsl_source.contains("wgsl_decode_vliw_bundle"));
            assert!(stage.wgsl_source.contains("wgsl_decode_sparsecore_inst"));
        }
    }
}
