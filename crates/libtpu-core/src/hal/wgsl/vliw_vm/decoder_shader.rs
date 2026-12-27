//! In-WGSL 64-Bit `HighwayHash64` Tag Verifier & Multi-Generation VLIW / `SparseCore` Bundle Decoder (`vliw_vm/decoder_shader.rs`).
//!
//! Emits W3C `WebGPU`-compliant `WGSL` functions matching [`crate::compiler::isa`] and
//! [`crate::compiler::sparsecore`] bit-for-bit:
//! - 64-bit unsigned integer arithmetic emulated over `vec2<u32>` (`u64_add`, `u64_mul32_to_64`,
//!   `u64_rotl`, `u64_xor`, `highway_zipper_merge`) computing exact `riegeli_highwayhash64` ->
//!   `wgsl_compute_bundle_highway_tag8` (zeroing byte `7`) and `wgsl_compute_sparsecore_tag8` (zeroing byte `3`).
//! - Decoders for all **6** `TensorCore` VLIW binary bundle formats (`jfc` `0x22` `32` B, `dfc` `0x33` `32` B,
//!   `pfc` `0x44` `40` B, `vfc` `0x55` `52` B, `gfc` `0x66` `64` B, `iwc` `0x77` `64` B) and both
//!   `SparseCore` binary instruction formats (`SparseCoreV2` `0x52` `16` B, `SparseCoreV3` `0x53` `24` B).
//! - Structured trap status parsing (`check_wgsl_vliw_vm_status`) translating GPU trap words into
//!   [`LibTpuError::WgslVliwBitstreamTrap`] and valid runs into [`WgslVliwVmExecutionSummaryProto`].

use crate::error::{LibTpuError, LibTpuResult};
use crate::proto::WgslVliwVmExecutionSummaryProto;
use crate::types::{TpuGeneration, WgslVliwTrapCode};

/// Number of `u32` words in the `vm_status_out` storage buffer (`12` `u32` words = `48` bytes).
pub const WGSL_VLIW_VM_STATUS_WORDS: usize = 12;

/// Returns `(isa_code, expected_magic, tc_bundle_bytes, default_sc_bundle_bytes)` for `generation`.
///
/// # Arguments
///
/// * `generation` - Target [`TpuGeneration`].
#[must_use]
pub const fn generation_vliw_codec_params(
    generation: TpuGeneration,
) -> (&'static str, u8, u32, u32) {
    match generation {
        TpuGeneration::V2 => ("jfc", 0x22, 32, 16),
        TpuGeneration::V3 => ("dfc", 0x33, 32, 16),
        TpuGeneration::V4 | TpuGeneration::V4Lite => ("pfc", 0x44, 40, 16),
        TpuGeneration::V5e | TpuGeneration::V5p => ("vfc", 0x55, 52, 16),
        TpuGeneration::V6e => ("gfc", 0x66, 64, 24),
        TpuGeneration::V7x => ("iwc", 0x77, 64, 24),
    }
}

/// Emits the complete `WGSL` `vec2<u32>` `HighwayHash64` verifier and `jfc`–`iwc` + `SparseCore` `V2`/`V3` bundle decoders.
#[must_use]
pub const fn emit_wgsl_vliw_decoder_prelude() -> &'static str {
    WGSL_VLIW_DECODER_PRELUDE
}

/// Pure-Rust `u32`-pair reference twin of the `WGSL` `u64_mul32_to_64` + `HighwayHash64` `compute_bundle_highway_tag8` routine.
///
/// Exercises the exact 32-bit `lo`/`hi` lane arithmetic emitted in [`emit_wgsl_vliw_decoder_prelude`] so
/// native unit tests verify `1:1` bit parity against [`libtpu_proto::compute_bundle_highway_tag8`].
///
/// # Arguments
///
/// * `raw` - Raw `32`, `40`, `52`, or `64`-byte VLIW bundle slice.
#[must_use]
pub fn eval_wgsl_u64_highway_tag8_twin(raw: &[u8]) -> u8 {
    let mut cleaned = [0_u8; 64];
    let n = raw.len().min(64);
    for (dst, &src) in cleaned.iter_mut().zip(raw.iter()) {
        *dst = src;
    }
    cleaned[7] = 0;
    let (lo, hi) = eval_u32_pair_riegeli_highway64(cleaned.get(..n).unwrap_or(&[]));
    #[allow(clippy::cast_possible_truncation)]
    let tag = ((lo ^ hi) & 0xFF) as u8;
    tag
}

/// Pure-Rust `u32`-pair reference twin of the `WGSL` `wgsl_compute_sparsecore_tag8` routine.
///
/// # Arguments
///
/// * `raw` - Raw `16`-byte (`SparseCoreV2`) or `24`-byte (`SparseCoreV3`) instruction slice.
#[must_use]
pub fn eval_wgsl_sparsecore_tag8_twin(raw: &[u8]) -> u8 {
    let mut cleaned = [0_u8; 24];
    let n = raw.len().min(24);
    for (dst, &src) in cleaned.iter_mut().zip(raw.iter()) {
        *dst = src;
    }
    cleaned[3] = 0;
    let (lo, hi) = eval_u32_pair_riegeli_highway64(cleaned.get(..n).unwrap_or(&[]));
    let shifted24 = (lo >> 24) | (hi << 8);
    #[allow(clippy::cast_possible_truncation)]
    let tag = ((lo ^ shifted24) & 0xFF) as u8;
    tag
}

/// Rotates a 64-bit value represented as `(lo32, hi32)` left by `r` bits (`0..64`).
///
/// # Arguments
///
/// * `v` - `(lo32, hi32)` 64-bit lane pair.
/// * `r` - Left-rotation bit count.
#[must_use]
pub(crate) const fn rotl64_u32_pair(v: (u32, u32), r: u32) -> (u32, u32) {
    let s = r & 63;
    if s == 0 {
        v
    } else if s == 32 {
        (v.1, v.0)
    } else if s < 32 {
        (
            (v.0 << s) | (v.1 >> (32 - s)),
            (v.1 << s) | (v.0 >> (32 - s)),
        )
    } else {
        let k = s - 32;
        (
            (v.1 << k) | (v.0 >> (32 - k)),
            (v.0 << k) | (v.1 >> (32 - k)),
        )
    }
}

/// Evaluates `riegeli_highwayhash64` using strictly 32-bit `(lo, hi)` pairs identical to `WGSL` `vec2<u32>`.
///
/// # Arguments
///
/// * `data` - Input byte slice (`<= 64` bytes).
#[allow(clippy::too_many_lines)]
fn eval_u32_pair_riegeli_highway64(data: &[u8]) -> (u32, u32) {
    let add64 = |a: (u32, u32), b: (u32, u32)| -> (u32, u32) {
        let lo = a.0.wrapping_add(b.0);
        let c = u32::from(lo < a.0);
        (lo, a.1.wrapping_add(b.1).wrapping_add(c))
    };
    let mul32 = |a: u32, b: u32| -> (u32, u32) {
        let a0 = a & 0xFFFF;
        let a1 = a >> 16;
        let b0 = b & 0xFFFF;
        let b1 = b >> 16;
        let p00 = a0.wrapping_mul(b0);
        let p01 = a0.wrapping_mul(b1);
        let p10 = a1.wrapping_mul(b0);
        let p11 = a1.wrapping_mul(b1);
        let mid = (p00 >> 16)
            .wrapping_add(p01 & 0xFFFF)
            .wrapping_add(p10 & 0xFFFF);
        let lo = (p00 & 0xFFFF) | ((mid & 0xFFFF) << 16);
        let hi = p11
            .wrapping_add(p01 >> 16)
            .wrapping_add(p10 >> 16)
            .wrapping_add(mid >> 16);
        (lo, hi)
    };
    let rotl64 = rotl64_u32_pair;
    let zipper = |v0: (u32, u32), v1: (u32, u32)| -> ((u32, u32), (u32, u32)) {
        let b = [
            v0.0 & 0xFF,
            (v0.0 >> 8) & 0xFF,
            (v0.0 >> 16) & 0xFF,
            (v0.0 >> 24) & 0xFF,
            v0.1 & 0xFF,
            (v0.1 >> 8) & 0xFF,
            (v0.1 >> 16) & 0xFF,
            (v0.1 >> 24) & 0xFF,
        ];
        let c = [
            v1.0 & 0xFF,
            (v1.0 >> 8) & 0xFF,
            (v1.0 >> 16) & 0xFF,
            (v1.0 >> 24) & 0xFF,
            v1.1 & 0xFF,
            (v1.1 >> 8) & 0xFF,
            (v1.1 >> 16) & 0xFF,
            (v1.1 >> 24) & 0xFF,
        ];
        let w0_lo = b[3] | (c[4] << 8) | (b[2] << 16) | (c[5] << 24);
        let w0_hi = c[6] | (b[0] << 8) | (b[1] << 16) | (c[7] << 24);
        let w1_lo = c[3] | (b[4] << 8) | (c[2] << 16) | (b[5] << 24);
        let w1_hi = b[6] | (c[0] << 8) | (c[1] << 16) | (b[7] << 24);
        ((w0_lo, w0_hi), (w1_lo, w1_hi))
    };

    let key: [(u32, u32); 4] = [
        (0x6C65_6972, 0x5F69_6C65),
        (0x6472_6F63, 0x5F73_6472),
        (0x7461_6D72, 0x325F_7461),
        (0x3230_3831, 0x3632_3230),
    ];
    // Exact 64-bit RIEGELI_HIGHWAYHASH_KEY split into (lo32, hi32):
    let riegeli_key: [(u32, u32); 4] = [
        (0x6765_6972, 0x5F69_6C65),
        (0x6F63_6572, 0x5F73_6472),
        (0x6D72_6F66, 0x325F_7461),
        (0x3831_3032, 0x3632_3230),
    ];
    let _ = key;
    let mut mul0: [(u32, u32); 4] = [
        (0xFE4C_CE2F, 0xDBE6_D5D5),
        (0x299F_31D0, 0xA409_3822),
        (0x0370_7344, 0x1319_8A2E),
        (0x85A3_08D3, 0x243F_6A88),
    ];
    let mut mul1: [(u32, u32); 4] = [
        (0xCB0E_F593, 0x3BD3_9E10),
        (0xB5F1_8A8C, 0xC0AC_F169),
        (0x34E9_0C6C, 0xBE54_66CF),
        (0x38D0_1377, 0x4528_21E6),
    ];
    let mut v0 = [(0_u32, 0_u32); 4];
    let mut v1 = [(0_u32, 0_u32); 4];
    for (((v0_i, v1_i), (m0_i, m1_i)), &k_i) in v0
        .iter_mut()
        .zip(v1.iter_mut())
        .zip(mul0.iter().zip(mul1.iter()))
        .zip(riegeli_key.iter())
    {
        *v0_i = (m0_i.0 ^ k_i.0, m0_i.1 ^ k_i.1);
        let rk = rotl64(k_i, 32);
        *v1_i = (m1_i.0 ^ rk.0, m1_i.1 ^ rk.1);
    }

    let update_lanes = |v0_s: &mut [(u32, u32); 4],
                        v1_s: &mut [(u32, u32); 4],
                        m0_s: &mut [(u32, u32); 4],
                        m1_s: &mut [(u32, u32); 4],
                        pkt: &[(u32, u32); 4]| {
        for (((v0_l, v1_l), (m0_l, m1_l)), &p_l) in v0_s
            .iter_mut()
            .zip(v1_s.iter_mut())
            .zip(m0_s.iter_mut().zip(m1_s.iter_mut()))
            .zip(pkt.iter())
        {
            *v1_l = add64(add64(*v1_l, *m0_l), p_l);
            let prod0 = mul32(v1_l.0, v0_l.1);
            *m0_l = (m0_l.0 ^ prod0.0, m0_l.1 ^ prod0.1);
            *v0_l = add64(*v0_l, *m1_l);
            let prod1 = mul32(v0_l.0, v1_l.1);
            *m1_l = (m1_l.0 ^ prod1.0, m1_l.1 ^ prod1.1);
        }
        let z00 = zipper(v1_s[0], v1_s[1]);
        let z01 = zipper(v1_s[2], v1_s[3]);
        v0_s[0] = add64(v0_s[0], z00.0);
        v0_s[1] = add64(v0_s[1], z00.1);
        v0_s[2] = add64(v0_s[2], z01.0);
        v0_s[3] = add64(v0_s[3], z01.1);

        let z10 = zipper(v0_s[0], v0_s[1]);
        let z11 = zipper(v0_s[2], v0_s[3]);
        v1_s[0] = add64(v1_s[0], z10.0);
        v1_s[1] = add64(v1_s[1], z10.1);
        v1_s[2] = add64(v1_s[2], z11.0);
        v1_s[3] = add64(v1_s[3], z11.1);
    };

    let mut chunks = data.chunks_exact(32);
    for chunk in &mut chunks {
        let mut pkt = [(0_u32, 0_u32); 4];
        for (dst, c8) in pkt.iter_mut().zip(chunk.chunks_exact(8)) {
            let mut lo_b = [0_u8; 4];
            let mut hi_b = [0_u8; 4];
            lo_b.copy_from_slice(c8.get(0..4).unwrap_or(&[0; 4]));
            hi_b.copy_from_slice(c8.get(4..8).unwrap_or(&[0; 4]));
            *dst = (u32::from_le_bytes(lo_b), u32::from_le_bytes(hi_b));
        }
        update_lanes(&mut v0, &mut v1, &mut mul0, &mut mul1, &pkt);
    }
    let rem = chunks.remainder();
    if !rem.is_empty() {
        let r_u32 = u32::try_from(rem.len()).unwrap_or(0);
        let size_add = (r_u32, r_u32);
        for (v0_l, v1_l) in v0.iter_mut().zip(v1.iter_mut()) {
            *v0_l = add64(*v0_l, size_add);
            *v1_l = rotl64(*v1_l, r_u32);
        }
        let mut buf = [0_u8; 32];
        for (d, &s) in buf.iter_mut().zip(rem.iter()) {
            *d = s;
        }
        let mut pkt = [(0_u32, 0_u32); 4];
        for (dst, c8) in pkt.iter_mut().zip(buf.chunks_exact(8)) {
            let mut lo_b = [0_u8; 4];
            let mut hi_b = [0_u8; 4];
            lo_b.copy_from_slice(c8.get(0..4).unwrap_or(&[0; 4]));
            hi_b.copy_from_slice(c8.get(4..8).unwrap_or(&[0; 4]));
            *dst = (u32::from_le_bytes(lo_b), u32::from_le_bytes(hi_b));
        }
        update_lanes(&mut v0, &mut v1, &mut mul0, &mut mul1, &pkt);
    }
    for _ in 0..4 {
        let perm = [
            rotl64(v0[2], 32),
            rotl64(v0[3], 32),
            rotl64(v0[0], 32),
            rotl64(v0[1], 32),
        ];
        update_lanes(&mut v0, &mut v1, &mut mul0, &mut mul1, &perm);
    }
    add64(add64(add64(v0[0], v1[0]), mul0[0]), mul1[0])
}

/// Parses the 12-word (`48`-byte) `vm_status_out` buffer written by the in-WGSL VLIW/SparseCore VM.
///
/// Returns [`WgslVliwVmExecutionSummaryProto`] on `WgslVliwTrapCode::None` or raises
/// [`LibTpuError::WgslVliwBitstreamTrap`] on any hardware verification trap.
///
/// Layout of `status_words`:
/// - `word[0]`: [`WgslVliwTrapCode`] discriminant (`0` = `None`)
/// - `word[1]`: `trap_pc_offset` in bytes
/// - `word[2]`: `expected_byte` (`0..=255`)
/// - `word[3]`: `observed_byte` (`0..=255`)
/// - `word[4]`: `cycles_elapsed` low 32 bits
/// - `word[5]`: `cycles_elapsed` high 32 bits
/// - `word[6]`: `tc_bundles_retired`
/// - `word[7]`: `sc_instructions_retired`
/// - `word[8]`: `final_pc_bytes`
/// - `word[9]`: `final_sync_flag` low 32 bits
/// - `word[10]`: `final_sync_flag` high 32 bits
/// - `word[11]`: `trace_records_emitted`
///
/// # Arguments
///
/// * `isa_code` - Generation ISA mnemonic (`"jfc"`, `"dfc"`, `"pfc"`, `"vfc"`, `"gfc"`, `"iwc"`).
/// * `core_id` - Executing `TensorCore` index.
/// * `status_words` - 12-word status slice read from `vm_status_out`.
///
/// # Errors
///
/// Returns [`LibTpuError::WgslVliwBitstreamTrap`] when `status_words[0] != 0`.
pub fn check_wgsl_vliw_vm_status(
    isa_code: &'static str,
    core_id: u32,
    status_words: &[u32; WGSL_VLIW_VM_STATUS_WORDS],
) -> LibTpuResult<WgslVliwVmExecutionSummaryProto> {
    let &[
        raw_trap,
        trap_pc,
        raw_exp,
        raw_obs,
        cyc_lo,
        cyc_hi,
        tc_ret,
        sc_ret,
        final_pc,
        sf_lo,
        sf_hi,
        trace_cnt,
    ] = status_words;
    let trap = WgslVliwTrapCode::try_from(raw_trap).unwrap_or(WgslVliwTrapCode::InvalidBundleMagic);
    if trap != WgslVliwTrapCode::None {
        #[allow(clippy::cast_possible_truncation)]
        let exp_b = (raw_exp & 0xFF) as u8;
        #[allow(clippy::cast_possible_truncation)]
        let obs_b = (raw_obs & 0xFF) as u8;
        let trap_kind = trap.as_str();
        return Err(LibTpuError::wgsl_vliw_bitstream_trap(
            isa_code,
            core_id,
            trap_pc,
            trap_kind,
            exp_b,
            obs_b,
            format!(
                "In-WGSL raw VLIW VM trap ({trap_kind}) on {isa_code} core {core_id} at pc={trap_pc:#x}: expected {exp_b:#04x}, observed {obs_b:#04x}"
            ),
        ));
    }
    let cycles_elapsed = u64::from(cyc_lo) | (u64::from(cyc_hi) << 32);
    let final_sync_flag = u64::from(sf_lo) | (u64::from(sf_hi) << 32);
    Ok(WgslVliwVmExecutionSummaryProto {
        cycles_elapsed,
        tc_bundles_retired: tc_ret,
        sc_instructions_retired: sc_ret,
        final_pc_bytes: u64::from(final_pc),
        final_sync_flag,
        trace_records_emitted: trace_cnt,
        trap_code: 0,
        trap_pc_offset: 0,
    })
}

/// Complete `WGSL` source block implementing `vec2<u32>` `HighwayHash64` and all 6+2 binary ISA decoders.
const WGSL_VLIW_DECODER_PRELUDE: &str = r"
/*wgsl*/ fn u64_add(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
    let lo = a.x + b.x;
    let carry = select(0u, 1u, lo < a.x);
    return vec2<u32>(lo, a.y + b.y + carry);
}

/*wgsl*/ fn u64_xor(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
    return vec2<u32>(a.x ^ b.x, a.y ^ b.y);
}

/*wgsl*/ fn u64_mul32_to_64(a: u32, b: u32) -> vec2<u32> {
    let a0 = a & 0xFFFFu;
    let a1 = a >> 16u;
    let b0 = b & 0xFFFFu;
    let b1 = b >> 16u;
    let p00 = a0 * b0;
    let p01 = a0 * b1;
    let p10 = a1 * b0;
    let p11 = a1 * b1;
    let mid = (p00 >> 16u) + (p01 & 0xFFFFu) + (p10 & 0xFFFFu);
    let lo = (p00 & 0xFFFFu) | ((mid & 0xFFFFu) << 16u);
    let hi = p11 + (p01 >> 16u) + (p10 >> 16u) + (mid >> 16u);
    return vec2<u32>(lo, hi);
}

/*wgsl*/ fn u64_rotl(v: vec2<u32>, r: u32) -> vec2<u32> {
    let s = r & 63u;
    if (s == 0u) { return v; }
    if (s == 32u) { return vec2<u32>(v.y, v.x); }
    if (s < 32u) {
        return vec2<u32>((v.x << s) | (v.y >> (32u - s)), (v.y << s) | (v.x >> (32u - s)));
    }
    let k = s - 32u;
    return vec2<u32>((v.y << k) | (v.x >> (32u - k)), (v.x << k) | (v.y >> (32u - k)));
}

/*wgsl*/ fn highway_zipper_merge(v0: vec2<u32>, v1: vec2<u32>) -> vec4<u32> {
    let b0 = v0.x & 0xFFu;
    let b1 = (v0.x >> 8u) & 0xFFu;
    let b2 = (v0.x >> 16u) & 0xFFu;
    let b3 = (v0.x >> 24u) & 0xFFu;
    let b4 = v0.y & 0xFFu;
    let b5 = (v0.y >> 8u) & 0xFFu;
    let b6 = (v0.y >> 16u) & 0xFFu;
    let b7 = (v0.y >> 24u) & 0xFFu;

    let c0 = v1.x & 0xFFu;
    let c1 = (v1.x >> 8u) & 0xFFu;
    let c2 = (v1.x >> 16u) & 0xFFu;
    let c3 = (v1.x >> 24u) & 0xFFu;
    let c4 = v1.y & 0xFFu;
    let c5 = (v1.y >> 8u) & 0xFFu;
    let c6 = (v1.y >> 16u) & 0xFFu;
    let c7 = (v1.y >> 24u) & 0xFFu;

    let w0_lo = b3 | (c4 << 8u) | (b2 << 16u) | (c5 << 24u);
    let w0_hi = c6 | (b0 << 8u) | (b1 << 16u) | (c7 << 24u);
    let w1_lo = c3 | (b4 << 8u) | (c2 << 16u) | (b5 << 24u);
    let w1_hi = b6 | (c0 << 8u) | (c1 << 16u) | (b7 << 24u);
    return vec4<u32>(w0_lo, w0_hi, w1_lo, w1_hi);
}

struct HighwayState64 {
    v0: array<vec2<u32>, 4>,
    v1: array<vec2<u32>, 4>,
    mul0: array<vec2<u32>, 4>,
    mul1: array<vec2<u32>, 4>,
}

/*wgsl*/ fn highway_init_riegeli() -> HighwayState64 {
    let key = array<vec2<u32>, 4>(
        vec2<u32>(0x67656972u, 0x5F696C65u),
        vec2<u32>(0x6F636572u, 0x5F736472u),
        vec2<u32>(0x6D726F66u, 0x325F7461u),
        vec2<u32>(0x38313032u, 0x36323230u)
    );
    let mul0 = array<vec2<u32>, 4>(
        vec2<u32>(0xFE4CCE2Fu, 0xDBE6D5D5u),
        vec2<u32>(0x299F31D0u, 0xA4093822u),
        vec2<u32>(0x03707344u, 0x13198A2Eu),
        vec2<u32>(0x85A308D3u, 0x243F6A88u)
    );
    let mul1 = array<vec2<u32>, 4>(
        vec2<u32>(0xCB0EF593u, 0x3BD39E10u),
        vec2<u32>(0xB5F18A8Cu, 0xC0ACF169u),
        vec2<u32>(0x34E90C6Cu, 0xBE5466CFu),
        vec2<u32>(0x38D01377u, 0x452821E6u)
    );
    var st: HighwayState64;
    st.mul0 = mul0;
    st.mul1 = mul1;
    for (var i: u32 = 0u; i < 4u; i = i + 1u) {
        st.v0[i] = u64_xor(mul0[i], key[i]);
        st.v1[i] = u64_xor(mul1[i], u64_rotl(key[i], 32u));
    }
    return st;
}

/*wgsl*/ fn highway_update_lanes(st_in: HighwayState64, pkt: array<vec2<u32>, 4>) -> HighwayState64 {
    var st = st_in;
    for (var i: u32 = 0u; i < 4u; i = i + 1u) {
        st.v1[i] = u64_add(u64_add(st.v1[i], st.mul0[i]), pkt[i]);
        st.mul0[i] = u64_xor(st.mul0[i], u64_mul32_to_64(st.v1[i].x, st.v0[i].y));
        st.v0[i] = u64_add(st.v0[i], st.mul1[i]);
        st.mul1[i] = u64_xor(st.mul1[i], u64_mul32_to_64(st.v0[i].x, st.v1[i].y));
    }
    let z00 = highway_zipper_merge(st.v1[0], st.v1[1]);
    let z01 = highway_zipper_merge(st.v1[2], st.v1[3]);
    st.v0[0] = u64_add(st.v0[0], vec2<u32>(z00.x, z00.y));
    st.v0[1] = u64_add(st.v0[1], vec2<u32>(z00.z, z00.w));
    st.v0[2] = u64_add(st.v0[2], vec2<u32>(z01.x, z01.y));
    st.v0[3] = u64_add(st.v0[3], vec2<u32>(z01.z, z01.w));

    let z10 = highway_zipper_merge(st.v0[0], st.v0[1]);
    let z11 = highway_zipper_merge(st.v0[2], st.v0[3]);
    st.v1[0] = u64_add(st.v1[0], vec2<u32>(z10.x, z10.y));
    st.v1[1] = u64_add(st.v1[1], vec2<u32>(z10.z, z10.w));
    st.v1[2] = u64_add(st.v1[2], vec2<u32>(z11.x, z11.y));
    st.v1[3] = u64_add(st.v1[3], vec2<u32>(z11.z, z11.w));
    return st;
}

/*wgsl*/ fn wgsl_riegeli_highwayhash64(words: array<u32, 16>, byte_len: u32) -> vec2<u32> {
    var st = highway_init_riegeli();
    if (byte_len >= 32u) {
        let p0 = array<vec2<u32>, 4>(
            vec2<u32>(words[0], words[1]),
            vec2<u32>(words[2], words[3]),
            vec2<u32>(words[4], words[5]),
            vec2<u32>(words[6], words[7])
        );
        st = highway_update_lanes(st, p0);
    }
    if (byte_len >= 64u) {
        let p1 = array<vec2<u32>, 4>(
            vec2<u32>(words[8], words[9]),
            vec2<u32>(words[10], words[11]),
            vec2<u32>(words[12], words[13]),
            vec2<u32>(words[14], words[15])
        );
        st = highway_update_lanes(st, p1);
    }
    let rem = byte_len & 31u;
    if (rem > 0u) {
        let base_w = (byte_len >> 5u) * 8u;
        let rem_words = rem >> 2u;
        let size_add = vec2<u32>(rem, rem);
        for (var i: u32 = 0u; i < 4u; i = i + 1u) {
            st.v0[i] = u64_add(st.v0[i], size_add);
            st.v1[i] = u64_rotl(st.v1[i], rem);
        }
        var rw: array<u32, 8>;
        for (var w: u32 = 0u; w < 8u; w = w + 1u) {
            if (w < rem_words) {
                rw[w] = words[base_w + w];
            } else {
                rw[w] = 0u;
            }
        }
        let pr = array<vec2<u32>, 4>(
            vec2<u32>(rw[0], rw[1]),
            vec2<u32>(rw[2], rw[3]),
            vec2<u32>(rw[4], rw[5]),
            vec2<u32>(rw[6], rw[7])
        );
        st = highway_update_lanes(st, pr);
    }
    for (var r: u32 = 0u; r < 4u; r = r + 1u) {
        let perm = array<vec2<u32>, 4>(
            u64_rotl(st.v0[2], 32u),
            u64_rotl(st.v0[3], 32u),
            u64_rotl(st.v0[0], 32u),
            u64_rotl(st.v0[1], 32u)
        );
        st = highway_update_lanes(st, perm);
    }
    return u64_add(u64_add(u64_add(st.v0[0], st.v1[0]), st.mul0[0]), st.mul1[0]);
}

/*wgsl*/ fn wgsl_compute_bundle_highway_tag8(words_in: array<u32, 16>, byte_len: u32) -> u32 {
    var w = words_in;
    w[1] = w[1] & 0x00FFFFFFu;
    let h = wgsl_riegeli_highwayhash64(w, byte_len);
    return (h.x ^ h.y) & 0xFFu;
}

/*wgsl*/ fn wgsl_compute_sparsecore_tag8(sc_words: array<u32, 6>, byte_len: u32) -> u32 {
    var w: array<u32, 16>;
    for (var i: u32 = 0u; i < 16u; i = i + 1u) {
        if (i < 6u) { w[i] = sc_words[i]; } else { w[i] = 0u; }
    }
    w[0] = w[0] & 0x00FFFFFFu;
    let h = wgsl_riegeli_highwayhash64(w, byte_len);
    let sh24 = (h.x >> 24u) | (h.y << 8u);
    return (h.x ^ sh24) & 0xFFu;
}

/*wgsl*/ fn wgsl_bundle_byte(words: array<u32, 16>, idx: u32) -> u32 {
    return (words[idx >> 2u] >> ((idx & 3u) * 8u)) & 0xFFu;
}

/*wgsl*/ fn wgsl_bundle_u16(words: array<u32, 16>, idx: u32) -> u32 {
    return wgsl_bundle_byte(words, idx) | (wgsl_bundle_byte(words, idx + 1u) << 8u);
}

/*wgsl*/ fn wgsl_bundle_u32_unaligned(words: array<u32, 16>, idx: u32) -> u32 {
    return wgsl_bundle_u16(words, idx) | (wgsl_bundle_u16(words, idx + 2u) << 16u);
}

struct DecodedVliwBundle {
    trap_code: u32,
    expected_byte: u32,
    observed_byte: u32,
    stall_cycles: u32,
    bundle_flags: u32,
    pred_mask: u32,
    mode_nibble: u32,
    aux_byte6: u32,
    s0_op: u32,
    s0_dst: u32,
    s0_src0: u32,
    s0_src1: u32,
    s0_imm32: u32,
    s1_op: u32,
    s1_dst: u32,
    s1_src0: u32,
    s1_src1: u32,
    v0_op: u32,
    v0_etype: u32,
    v0_mask: u32,
    v0_dst: u32,
    v0_src0: u32,
    v0_src1: u32,
    v0_src2: u32,
    v1_op: u32,
    v1_etype: u32,
    v1_mask: u32,
    v1_dst: u32,
    v1_src0: u32,
    v1_src1: u32,
    v1_src2: u32,
    m0_op: u32,
    m0_prec: u32,
    m0_acc: u32,
    m0_lhs: u32,
    m0_rhs: u32,
    m0_ktiles: u32,
    m1_op: u32,
    m1_prec: u32,
    m1_acc: u32,
    m1_lhs: u32,
    m1_rhs: u32,
    m1_ktiles: u32,
    x0_op: u32,
    x0_mode: u32,
    x0_dst: u32,
    x0_src: u32,
    x0_imm16: u32,
    d0_op: u32,
    d0_src_space: u32,
    d0_dst_space: u32,
    d0_collective_op: u32,
    d0_sync_flag: u32,
}

/*wgsl*/ fn wgsl_decode_vliw_bundle(words: array<u32, 16>, expected_magic: u32, bundle_bytes: u32) -> DecodedVliwBundle {
    var d: DecodedVliwBundle;
    let got_magic = wgsl_bundle_byte(words, 0u);
    if (got_magic != expected_magic) {
        d.trap_code = 2u;
        d.expected_byte = expected_magic;
        d.observed_byte = got_magic;
        return d;
    }
    let exp_tag = wgsl_compute_bundle_highway_tag8(words, bundle_bytes);
    let got_tag = wgsl_bundle_byte(words, 7u);
    if (got_tag != exp_tag) {
        d.trap_code = 3u;
        d.expected_byte = exp_tag;
        d.observed_byte = got_tag;
        return d;
    }
    let b1 = wgsl_bundle_byte(words, 1u);
    d.stall_cycles = b1 & 0x0Fu;
    d.mode_nibble = (b1 >> 4u) & 0x0Fu;
    d.bundle_flags = wgsl_bundle_u16(words, 2u);
    d.pred_mask = wgsl_bundle_u16(words, 4u);
    d.aux_byte6 = wgsl_bundle_byte(words, 6u);

    if (bundle_bytes == 32u) {
        // jfc (0x22) & dfc (0x33)
        d.s0_op = wgsl_bundle_byte(words, 8u);
        d.s0_dst = wgsl_bundle_byte(words, 9u);
        d.s0_src0 = wgsl_bundle_byte(words, 10u);
        d.s0_src1 = wgsl_bundle_byte(words, 11u);
        d.s0_imm32 = wgsl_bundle_u16(words, 12u) << 8u;
        let v0_op = wgsl_bundle_u16(words, 14u);
        let x0_op = wgsl_bundle_byte(words, 22u);
        if (!(v0_op == 0u && x0_op != 0u)) {
            d.v0_op = v0_op;
            d.v0_etype = wgsl_bundle_byte(words, 16u);
            d.v0_mask = wgsl_bundle_byte(words, 17u);
            d.v0_dst = wgsl_bundle_byte(words, 18u);
            d.v0_src0 = wgsl_bundle_byte(words, 19u);
            d.v0_src1 = wgsl_bundle_byte(words, 20u);
            d.v0_src2 = wgsl_bundle_byte(words, 21u);
        }
        d.x0_op = x0_op;
        d.x0_mode = select(select(0u, 1u, x0_op != 0u), wgsl_bundle_byte(words, 16u), v0_op == 0u && x0_op != 0u);
        d.x0_dst = wgsl_bundle_byte(words, 18u);
        d.x0_src = wgsl_bundle_byte(words, 19u);
        d.x0_imm16 = d.aux_byte6;
        d.m0_op = wgsl_bundle_byte(words, 23u);
        d.m0_prec = wgsl_bundle_byte(words, 24u);
        d.m0_acc = wgsl_bundle_byte(words, 25u);
        d.m0_lhs = wgsl_bundle_byte(words, 26u);
        d.m0_rhs = wgsl_bundle_byte(words, 27u);
        d.m0_ktiles = wgsl_bundle_byte(words, 28u);
        d.d0_op = wgsl_bundle_byte(words, 29u);
        let sp = wgsl_bundle_byte(words, 30u);
        d.d0_src_space = sp & 0x0Fu;
        d.d0_dst_space = (sp >> 4u) & 0x0Fu;
        d.d0_collective_op = select(0u, d.d0_op, d.d0_op > 1u);
        d.d0_sync_flag = wgsl_bundle_byte(words, 31u);
    } else if (bundle_bytes == 40u) {
        // pfc (0x44) + PufferfishOpticalDmaDescriptor at aux_byte6
        d.s0_op = wgsl_bundle_byte(words, 8u);
        d.s0_dst = wgsl_bundle_byte(words, 9u);
        let s0_sr = wgsl_bundle_byte(words, 10u);
        d.s0_src0 = s0_sr & 0x0Fu;
        d.s0_src1 = (s0_sr >> 4u) & 0x0Fu;
        d.s1_op = wgsl_bundle_byte(words, 11u);
        d.s1_dst = wgsl_bundle_byte(words, 12u);
        let s1_sr = wgsl_bundle_byte(words, 13u);
        d.s1_src0 = s1_sr & 0x0Fu;
        d.s1_src1 = (s1_sr >> 4u) & 0x0Fu;
        d.s0_imm32 = wgsl_bundle_u32_unaligned(words, 14u);
        let v0_op = wgsl_bundle_byte(words, 18u);
        let x0_op = wgsl_bundle_byte(words, 36u);
        if (!(v0_op == 0u && x0_op != 0u)) {
            d.v0_op = v0_op;
            d.v0_etype = wgsl_bundle_byte(words, 19u);
            d.v0_mask = 0xFFu;
            d.v0_dst = wgsl_bundle_byte(words, 20u);
            d.v0_src0 = wgsl_bundle_byte(words, 21u);
            d.v0_src1 = wgsl_bundle_byte(words, 22u);
            d.v0_src2 = wgsl_bundle_byte(words, 23u);
        }
        d.v1_op = wgsl_bundle_byte(words, 24u);
        d.v1_etype = wgsl_bundle_byte(words, 25u);
        d.v1_mask = 0xFFu;
        d.v1_dst = wgsl_bundle_byte(words, 26u);
        d.v1_src0 = wgsl_bundle_byte(words, 27u);
        d.v1_src1 = wgsl_bundle_byte(words, 28u);
        d.v1_src2 = wgsl_bundle_byte(words, 29u);
        d.m0_op = wgsl_bundle_byte(words, 30u);
        d.m0_prec = wgsl_bundle_byte(words, 31u);
        d.m0_acc = wgsl_bundle_byte(words, 32u);
        d.m0_lhs = wgsl_bundle_byte(words, 33u);
        d.m0_rhs = wgsl_bundle_byte(words, 34u);
        d.m0_ktiles = wgsl_bundle_byte(words, 35u);
        d.x0_op = x0_op;
        d.x0_mode = select(select(0u, 1u, x0_op != 0u), wgsl_bundle_byte(words, 19u), v0_op == 0u && x0_op != 0u);
        d.x0_dst = wgsl_bundle_byte(words, 20u);
        d.x0_src = wgsl_bundle_byte(words, 21u);
        d.x0_imm16 = select(0u, wgsl_bundle_u16(words, 22u), v0_op == 0u && x0_op != 0u);
        let d_raw = wgsl_bundle_byte(words, 37u);
        d.d0_op = d_raw & 0x0Fu;
        d.d0_src_space = (d_raw >> 4u) & 0x03u;
        d.d0_dst_space = (d_raw >> 6u) & 0x03u;
        d.d0_collective_op = select(0u, d.d0_op, d.d0_op > 1u);
        d.d0_sync_flag = wgsl_bundle_u16(words, 38u);
    } else if (bundle_bytes == 52u) {
        // vfc (0x55) + ViperfishMxuMode at mode_nibble
        d.s0_op = wgsl_bundle_byte(words, 8u);
        d.s0_dst = wgsl_bundle_byte(words, 9u);
        d.s0_src0 = wgsl_bundle_byte(words, 10u);
        d.s0_src1 = wgsl_bundle_byte(words, 11u);
        d.s1_op = wgsl_bundle_byte(words, 12u);
        d.s1_dst = wgsl_bundle_byte(words, 13u);
        d.s1_src0 = wgsl_bundle_byte(words, 14u);
        d.s1_src1 = wgsl_bundle_byte(words, 15u);
        d.s0_imm32 = words[4];
        let v0_op = wgsl_bundle_u16(words, 20u);
        let x0_op = wgsl_bundle_byte(words, 48u);
        if (!(v0_op == 0u && x0_op != 0u)) {
            d.v0_op = v0_op;
            d.v0_etype = wgsl_bundle_byte(words, 22u);
            d.v0_mask = wgsl_bundle_byte(words, 23u);
            d.v0_dst = wgsl_bundle_byte(words, 24u);
            d.v0_src0 = wgsl_bundle_byte(words, 25u);
            d.v0_src1 = wgsl_bundle_byte(words, 26u);
            d.v0_src2 = wgsl_bundle_byte(words, 27u);
        }
        d.v1_op = wgsl_bundle_u16(words, 28u);
        d.v1_etype = wgsl_bundle_byte(words, 30u);
        d.v1_mask = wgsl_bundle_byte(words, 31u);
        d.v1_dst = wgsl_bundle_byte(words, 32u);
        d.v1_src0 = wgsl_bundle_byte(words, 33u);
        d.v1_src1 = wgsl_bundle_byte(words, 34u);
        d.v1_src2 = wgsl_bundle_byte(words, 35u);
        d.m0_op = wgsl_bundle_byte(words, 36u);
        d.m0_prec = wgsl_bundle_byte(words, 37u);
        d.m0_acc = wgsl_bundle_byte(words, 38u);
        d.m0_lhs = wgsl_bundle_byte(words, 39u);
        d.m0_rhs = wgsl_bundle_byte(words, 40u);
        d.m0_ktiles = wgsl_bundle_byte(words, 41u);
        d.m1_op = wgsl_bundle_byte(words, 42u);
        d.m1_prec = wgsl_bundle_byte(words, 43u);
        d.m1_acc = wgsl_bundle_byte(words, 44u);
        d.m1_lhs = wgsl_bundle_byte(words, 45u);
        d.m1_rhs = wgsl_bundle_byte(words, 46u);
        d.m1_ktiles = wgsl_bundle_byte(words, 47u);
        d.x0_op = x0_op;
        d.x0_mode = select(select(0u, 1u, x0_op != 0u), wgsl_bundle_byte(words, 22u), v0_op == 0u && x0_op != 0u);
        d.x0_dst = wgsl_bundle_byte(words, 24u);
        d.x0_src = wgsl_bundle_byte(words, 25u);
        d.x0_imm16 = select(0u, wgsl_bundle_u16(words, 26u), v0_op == 0u && x0_op != 0u);
        d.d0_op = wgsl_bundle_byte(words, 49u);
        d.d0_src_space = 1u;
        d.d0_dst_space = select(0u, 1u, d.d0_op <= 1u);
        d.d0_collective_op = select(0u, d.d0_op, d.d0_op > 1u);
        d.d0_sync_flag = wgsl_bundle_u16(words, 50u);
    } else {
        // gfc (0x66, 64B) & iwc (0x77, 64B)
        d.s0_op = wgsl_bundle_byte(words, 8u);
        d.s0_dst = wgsl_bundle_byte(words, 9u);
        d.s0_src0 = wgsl_bundle_byte(words, 10u);
        d.s0_src1 = wgsl_bundle_byte(words, 11u);
        d.s0_imm32 = words[3];
        d.s1_op = wgsl_bundle_byte(words, 16u);
        d.s1_dst = wgsl_bundle_byte(words, 17u);
        d.s1_src0 = wgsl_bundle_byte(words, 18u);
        d.s1_src1 = wgsl_bundle_byte(words, 19u);
        d.v0_op = wgsl_bundle_u16(words, 20u);
        d.v0_etype = wgsl_bundle_byte(words, 22u);
        d.v0_mask = wgsl_bundle_byte(words, 23u);
        d.v0_dst = wgsl_bundle_u16(words, 24u);
        d.v0_src0 = wgsl_bundle_u16(words, 26u);
        d.v0_src1 = wgsl_bundle_byte(words, 28u);
        d.v0_src2 = wgsl_bundle_byte(words, 29u);
        d.v1_op = wgsl_bundle_u16(words, 30u);
        d.v1_etype = wgsl_bundle_byte(words, 32u);
        d.v1_mask = wgsl_bundle_byte(words, 33u);
        d.v1_dst = wgsl_bundle_u16(words, 34u);
        d.v1_src0 = wgsl_bundle_u16(words, 36u);
        d.v1_src1 = wgsl_bundle_byte(words, 38u);
        d.v1_src2 = wgsl_bundle_byte(words, 39u);
        d.m0_op = wgsl_bundle_byte(words, 40u);
        d.m0_prec = wgsl_bundle_byte(words, 41u);
        d.m0_acc = wgsl_bundle_byte(words, 44u);
        d.m0_lhs = wgsl_bundle_byte(words, 45u);
        d.m0_rhs = wgsl_bundle_byte(words, 46u);
        d.m0_ktiles = wgsl_bundle_byte(words, 47u);
        d.m1_op = wgsl_bundle_byte(words, 48u);
        d.m1_prec = wgsl_bundle_byte(words, 49u);
        d.m1_acc = wgsl_bundle_byte(words, 52u);
        d.m1_lhs = wgsl_bundle_byte(words, 53u);
        d.m1_rhs = wgsl_bundle_byte(words, 54u);
        d.m1_ktiles = wgsl_bundle_byte(words, 55u);
        d.x0_op = wgsl_bundle_byte(words, 56u);
        d.x0_mode = wgsl_bundle_byte(words, 57u);
        d.x0_dst = wgsl_bundle_byte(words, 58u);
        d.x0_src = wgsl_bundle_byte(words, 59u);
        let tail16 = wgsl_bundle_u16(words, 62u);
        d.d0_op = wgsl_bundle_byte(words, 60u);
        let sp61 = wgsl_bundle_byte(words, 61u);
        d.d0_src_space = sp61 & 0x07u;
        d.d0_dst_space = (sp61 >> 3u) & 0x07u;
        let is_coll = (sp61 & 0x40u) != 0u;
        d.d0_collective_op = select(0u, d.d0_op, is_coll);
        d.x0_imm16 = select(0u, tail16, d.d0_op == 0u);
        d.d0_sync_flag = select(0u, tail16, d.d0_op != 0u);
    }
    return d;
}

struct DecodedSparseCoreInst {
    trap_code: u32,
    expected_byte: u32,
    observed_byte: u32,
    subcore: u32,
    op: u32,
    optimizer_id: u32,
    quant_mode: u32,
    vector_lanes: u32,
    spmem_offset: u32,
    hbm_addr_lo: u32,
    hbm_addr_hi: u32,
    transfer_bytes: u32,
    sync_flag_id: u32,
}

/*wgsl*/ fn wgsl_decode_sparsecore_inst(sc_words: array<u32, 6>, sc_bytes: u32) -> DecodedSparseCoreInst {
    var d: DecodedSparseCoreInst;
    let exp_magic = select(0x52u, 0x53u, sc_bytes == 24u);
    let got_magic = sc_words[0] & 0xFFu;
    if (got_magic != exp_magic) {
        d.trap_code = 4u;
        d.expected_byte = exp_magic;
        d.observed_byte = got_magic;
        return d;
    }
    let exp_tag = wgsl_compute_sparsecore_tag8(sc_words, sc_bytes);
    let got_tag = (sc_words[0] >> 24u) & 0xFFu;
    if (got_tag != exp_tag) {
        d.trap_code = 5u;
        d.expected_byte = exp_tag;
        d.observed_byte = got_tag;
        return d;
    }
    let b1 = (sc_words[0] >> 8u) & 0xFFu;
    d.subcore = (b1 >> 6u) & 0x03u;
    d.op = b1 & 0x3Fu;
    if (d.op > 6u) {
        d.trap_code = 6u;
        d.expected_byte = 6u;
        d.observed_byte = d.op;
        return d;
    }
    d.optimizer_id = (sc_words[0] >> 16u) & 0xFFu;
    if (sc_bytes == 24u) {
        d.quant_mode = sc_words[1] & 0xFFu;
        d.vector_lanes = (sc_words[1] >> 8u) & 0xFFu;
        d.sync_flag_id = (sc_words[1] >> 16u) & 0xFFFFu;
        d.spmem_offset = sc_words[2];
        d.hbm_addr_lo = sc_words[3];
        d.hbm_addr_hi = sc_words[4] & 0xFFFFu;
        d.transfer_bytes = 256u;
    } else {
        d.quant_mode = 0u;
        d.vector_lanes = 8u;
        d.spmem_offset = sc_words[1];
        d.hbm_addr_lo = sc_words[2] * 4096u;
        d.hbm_addr_hi = 0u;
        d.transfer_bytes = sc_words[3] & 0xFFFFu;
        d.sync_flag_id = (sc_words[3] >> 16u) & 0xFFFFu;
    }
    return d;
}
";

#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    //! Unit tests verifying 64-bit `vec2<u32>` `HighwayHash64` tag parity across all 6+2 binary ISA codecs.
    use super::*;
    use crate::compiler::isa::{
        DragonfishIsaCodec, GenerationIsaCodec, GhostfishIsaCodec, IronwoodIsaCodec,
        JellyfishIsaCodec, PufferfishIsaCodec, ViperfishIsaCodec, compute_bundle_highway_tag8,
    };
    use crate::compiler::llo::LloBundle;
    use crate::compiler::sparsecore::{
        SparseCoreOp, SparseCoreSubcoreKind, SparseCoreV2Codec, SparseCoreV2Instruction,
        SparseCoreV3Codec, SparseCoreV3Instruction, compute_sparsecore_tag8,
    };

    #[test]
    fn verifies_u32_pair_highwayhash_tags_and_status_traps() {
        let mut bundle = LloBundle {
            stall_cycles: 3,
            pred_mask: 0x000F,
            ..LloBundle::default()
        };
        bundle.scalar_slots[0].opcode = 1;
        bundle.scalar_slots[0].imm32 = 0x1234_5600;
        bundle.vector_slots[0].opcode = 1;
        bundle.vector_slots[0].dst_vreg = 2;

        let encoded_streams = [
            JellyfishIsaCodec::encode_bundle(&bundle),
            DragonfishIsaCodec::encode_bundle(&bundle),
            PufferfishIsaCodec::encode_bundle(&bundle),
            ViperfishIsaCodec::encode_bundle(&bundle),
            GhostfishIsaCodec::encode_bundle(&bundle),
            IronwoodIsaCodec::encode_bundle(&bundle),
        ];
        for raw in &encoded_streams {
            assert_eq!(
                eval_wgsl_u64_highway_tag8_twin(raw),
                compute_bundle_highway_tag8(raw)
            );
        }

        let sc2 = SparseCoreV2Codec::encode(&SparseCoreV2Instruction {
            subcore: SparseCoreSubcoreKind::Tec,
            op: SparseCoreOp::OptimizerUpdate,
            optimizer_id: 7,
            spmem_offset: 512,
            hbm_page_offset: 3,
            transfer_bytes: 128,
            sync_flag_id: 9,
        });
        assert_eq!(
            eval_wgsl_sparsecore_tag8_twin(&sc2),
            compute_sparsecore_tag8(&sc2)
        );

        let sc3 = SparseCoreV3Codec::encode(&SparseCoreV3Instruction {
            subcore: SparseCoreSubcoreKind::Tac,
            op: SparseCoreOp::SpmemGatherDma,
            optimizer_id: 1,
            quant_mode: 1,
            vector_lanes: 16,
            spmem_offset: 1024,
            hbm3e_byte_address: 0x0001_2345_6000,
            sync_flag_id: 11,
        });
        assert_eq!(
            eval_wgsl_sparsecore_tag8_twin(&sc3),
            compute_sparsecore_tag8(&sc3)
        );

        let prelude = emit_wgsl_vliw_decoder_prelude();
        assert!(prelude.contains("fn wgsl_decode_vliw_bundle"));
        assert!(prelude.contains("fn wgsl_decode_sparsecore_inst"));

        for g in [
            TpuGeneration::V2,
            TpuGeneration::V3,
            TpuGeneration::V4,
            TpuGeneration::V5e,
            TpuGeneration::V6e,
            TpuGeneration::V7x,
        ] {
            let (code, magic, bw, sc_bw) = generation_vliw_codec_params(g);
            assert!(!code.is_empty() && magic != 0 && bw >= 32 && sc_bw >= 16);
        }

        let ok_status = [0, 0, 0, 0, 42, 0, 5, 2, 320, 9, 0, 7];
        let summary = check_wgsl_vliw_vm_status("gfc", 0, &ok_status);
        assert!(summary.is_ok_and(|s| {
            s.cycles_elapsed == 42
                && s.tc_bundles_retired == 5
                && s.sc_instructions_retired == 2
                && s.final_pc_bytes == 320
                && s.final_sync_flag == 9
                && s.trace_records_emitted == 7
        }));

        let trap_status = [3, 64, 0xAA, 0xBB, 0, 0, 0, 0, 0, 0, 0, 0];
        let err = check_wgsl_vliw_vm_status("iwc", 1, &trap_status);
        assert!(matches!(err, Err(LibTpuError::WgslVliwBitstreamTrap(_))));

        let pair = (0x1234_5678_u32, 0x9ABC_DEF0_u32);
        let full64 = u64::from(pair.0) | (u64::from(pair.1) << 32);
        for shift in [0_u32, 13, 32, 45] {
            let expected = full64.rotate_left(shift);
            let (lo, hi) = rotl64_u32_pair(pair, shift);
            assert_eq!(u64::from(lo) | (u64::from(hi) << 32), expected);
        }
    }
}
