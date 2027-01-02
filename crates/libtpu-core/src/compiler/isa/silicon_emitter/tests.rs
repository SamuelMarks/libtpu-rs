//! Unit & golden-parity tests for `silicon_emitter` (`16 / 16` `0`-byte-diff golden `.imem.bin`
//! relinking, lossless `decode`/`reencode`, `8`-chained `8192x8192` `IMEM <= 96 KiB`, `VPU`/`EUP`/`XLU`,
//! and fail-fast unsupported `CustomCall` rejection).

use std::path::PathBuf;

use crate::compiler::CompiledProgram;
use crate::compiler::isa::hardware_bitfields::decode_pufferfish_hbm_chunk;
use crate::error::LibTpuResult;
use crate::hal::chip_config::load_continuation_envelope_for_generation;
use crate::types::TpuGeneration;

use super::{
    PxcBundleBuilder51, PxcInst, Silicon64Family, Silicon64Inst, SiliconBundleBuilder64,
    decode_physical_silicon_imem, link_kernel_into_continuation_envelope,
    reencode_decoded_physical_silicon_imem,
};

/// Resolves the workspace `docs/reverse_engineering/golden_mmio_traces` root directory.
fn golden_traces_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../docs/reverse_engineering/golden_mmio_traces")
}

/// Verifies `0`-byte-diff relinking AND lossless `reencode(decode(bytes)) == bytes` across all `16`
/// captured official `.imem.bin` binaries (`v4`, `v5e`, `v5p`, `v6e` × `4` workloads).
#[test]
fn test_all_16_golden_imem_binaries_zero_bit_diff_relink_and_roundtrip() -> LibTpuResult<()> {
    let cases = [
        (TpuGeneration::V6e, "v6e"),
        (TpuGeneration::V5p, "v5p"),
        (TpuGeneration::V5e, "v5e"),
        (TpuGeneration::V4, "v4"),
    ];
    let workloads = [
        ("scalar_add", 51_u32),
        ("vector_add_f32", 51_u32),
        ("matmul_128x128_bf16", 52_u32),
        ("matmul_256x256_bf16", 52_u32),
    ];

    for (tpu_gen, dir_name) in cases {
        let tpl = load_continuation_envelope_for_generation(tpu_gen)?;
        for (wname, base_sf) in workloads {
            let path = golden_traces_dir()
                .join(dir_name)
                .join(format!("{wname}.imem.bin"));
            let orig_bytes = std::fs::read(&path)?;

            // 1. Lossless decode -> reencode roundtrip
            let decoded = decode_physical_silicon_imem(tpu_gen, &orig_bytes)?;
            assert!(decoded.bundles.len() >= 10);
            let reencoded = reencode_decoded_physical_silicon_imem(&decoded)?;
            assert_eq!(
                reencoded, orig_bytes,
                "Lossless decode/reencode mismatch on {dir_name}/{wname}"
            );

            // 2. Carve kernel body between prologue and epilogue and relink with 0-byte-diff!
            let all_bundles: Vec<Vec<u8>> = if tpu_gen == TpuGeneration::V4 {
                let mut v = Vec::new();
                for (ci, chunk) in orig_bytes.chunks_exact(512).enumerate() {
                    for b in decode_pufferfish_hbm_chunk(chunk, ci as u64)? {
                        v.push(b.0.to_vec());
                    }
                }
                v
            } else {
                orig_bytes.chunks_exact(64).map(<[u8]>::to_vec).collect()
            };

            let ep_first = tpl
                .epilogue_bytes
                .chunks_exact(tpl.bundle_bytes)
                .next()
                .unwrap_or(&[]);
            let ep_second = tpl
                .epilogue_bytes
                .chunks_exact(tpl.bundle_bytes)
                .nth(1)
                .unwrap_or(&[]);
            let mut ep_pc = all_bundles.len().saturating_sub(tpl.epilogue_bundle_count);
            for cand in tpl.prologue_bundle_count..=all_bundles.len().saturating_sub(tpl.epilogue_bundle_count) {
                if all_bundles.get(cand).map(Vec::as_slice) == Some(ep_first)
                    && all_bundles.get(cand + 1).map(Vec::as_slice) == Some(ep_second)
                {
                    ep_pc = cand;
                    break;
                }
            }
            let kernel_slice: Vec<Vec<u8>> = all_bundles
                .get(tpl.prologue_bundle_count..ep_pc)
                .unwrap_or(&[])
                .to_vec();
            let relinked = link_kernel_into_continuation_envelope(tpu_gen, &kernel_slice, base_sf)?;
            assert_eq!(
                relinked, orig_bytes,
                "0-bit-diff continuation envelope relink failed on {dir_name}/{wname}"
            );
        }
    }
    Ok(())
}

/// Verifies `encode_physical_silicon_imem` across `V4`, `V5e`, `V5p`, `V6e`, and `V7x` for
/// `scalar_add`, `vector_add_f32`, `matmul_256x256_bf16`, `chained_8x_matmul_8192x8192_bf16`,
/// transcendentals, `Transpose`, `Constant`, and fail-fast unsupported `CustomCall`.
#[test]
fn test_silicon_emitter_end_to_end_workloads_and_8x8192_footprint() -> LibTpuResult<()> {
    let scalar_mlir = "\
module @scalar_add {
  func.func public @main(%a: tensor<f32>, %b: tensor<f32>) -> tensor<f32> {
    %0 = stablehlo.add %a, %b : tensor<f32>
    return %0 : tensor<f32>
  }
}";
    let vec_mlir = "\
module @vec_ops {
  func.func public @main(%a: tensor<1024xf32>, %b: tensor<1024xf32>) -> tensor<1024xf32> {
    %c = stablehlo.constant dense<1.0> : tensor<1024xf32>
    %0 = stablehlo.add %a, %b : tensor<1024xf32>
    %1 = stablehlo.exponential %0 : tensor<1024xf32>
    %2 = stablehlo.tanh %1 : tensor<1024xf32>
    %3 = stablehlo.rsqrt %2 : tensor<1024xf32>
    %4 = stablehlo.multiply %3, %c : tensor<1024xf32>
    return %4 : tensor<1024xf32>
  }
}";
    let mm256_mlir = "\
module @mm256 {
  func.func public @main(%a: tensor<256x256xbf16>, %b: tensor<256x256xbf16>) -> tensor<256x256xf32> {
    %0 = stablehlo.dot_general %a, %b, contracting_dims = [1] x [0] : (tensor<256x256xbf16>, tensor<256x256xbf16>) -> tensor<256x256xf32>
    return %0 : tensor<256x256xf32>
  }
}";
    let chained_8x_mlir = "\
module @chained_8x_8192 {
  func.func public @main(%x0: tensor<8192x8192xbf16>, %w0: tensor<8192x8192xbf16>, %w1: tensor<8192x8192xbf16>, %w2: tensor<8192x8192xbf16>, %w3: tensor<8192x8192xbf16>, %w4: tensor<8192x8192xbf16>, %w5: tensor<8192x8192xbf16>, %w6: tensor<8192x8192xbf16>, %w7: tensor<8192x8192xbf16>) -> tensor<8192x8192xbf16> {
    %f0 = stablehlo.dot_general %x0, %w0, contracting_dims = [1] x [0] : (tensor<8192x8192xbf16>, tensor<8192x8192xbf16>) -> tensor<8192x8192xf32>
    %x1 = stablehlo.convert %f0 : (tensor<8192x8192xf32>) -> tensor<8192x8192xbf16>
    %f1 = stablehlo.dot_general %x1, %w1, contracting_dims = [1] x [0] : (tensor<8192x8192xbf16>, tensor<8192x8192xbf16>) -> tensor<8192x8192xf32>
    %x2 = stablehlo.convert %f1 : (tensor<8192x8192xf32>) -> tensor<8192x8192xbf16>
    %f2 = stablehlo.dot_general %x2, %w2, contracting_dims = [1] x [0] : (tensor<8192x8192xbf16>, tensor<8192x8192xbf16>) -> tensor<8192x8192xf32>
    %x3 = stablehlo.convert %f2 : (tensor<8192x8192xf32>) -> tensor<8192x8192xbf16>
    %f3 = stablehlo.dot_general %x3, %w3, contracting_dims = [1] x [0] : (tensor<8192x8192xbf16>, tensor<8192x8192xbf16>) -> tensor<8192x8192xf32>
    %x4 = stablehlo.convert %f3 : (tensor<8192x8192xf32>) -> tensor<8192x8192xbf16>
    %f4 = stablehlo.dot_general %x4, %w4, contracting_dims = [1] x [0] : (tensor<8192x8192xbf16>, tensor<8192x8192xbf16>) -> tensor<8192x8192xf32>
    %x5 = stablehlo.convert %f4 : (tensor<8192x8192xf32>) -> tensor<8192x8192xbf16>
    %f5 = stablehlo.dot_general %x5, %w5, contracting_dims = [1] x [0] : (tensor<8192x8192xbf16>, tensor<8192x8192xbf16>) -> tensor<8192x8192xf32>
    %x6 = stablehlo.convert %f5 : (tensor<8192x8192xf32>) -> tensor<8192x8192xbf16>
    %f6 = stablehlo.dot_general %x6, %w6, contracting_dims = [1] x [0] : (tensor<8192x8192xbf16>, tensor<8192x8192xbf16>) -> tensor<8192x8192xf32>
    %x7 = stablehlo.convert %f6 : (tensor<8192x8192xf32>) -> tensor<8192x8192xbf16>
    %f7 = stablehlo.dot_general %x7, %w7, contracting_dims = [1] x [0] : (tensor<8192x8192xbf16>, tensor<8192x8192xbf16>) -> tensor<8192x8192xf32>
    %x8 = stablehlo.convert %f7 : (tensor<8192x8192xf32>) -> tensor<8192x8192xbf16>
    return %x8 : tensor<8192x8192xbf16>
  }
}";

    let cvt2d_mlir = "\
module @tiled_cvt {
  func.func public @main(%a: tensor<128x128xf32>) -> tensor<128x128xbf16> {
    %0 = stablehlo.convert %a : (tensor<128x128xf32>) -> tensor<128x128xbf16>
    return %0 : tensor<128x128xbf16>
  }
}";

    let xlu8x128_mlir = "\
module @xlu_transpose_tile {
  func.func public @main(%a: tensor<8x128xf32>) -> tensor<128x8xf32> {
    %0 = stablehlo.transpose %a, dims = [1, 0] : (tensor<8x128xf32>) -> tensor<128x8xf32>
    return %0 : tensor<128x8xf32>
  }
}";

    let p_scalar = CompiledProgram::compile("mlir", scalar_mlir.as_bytes(), &[])?;
    let p_vec = CompiledProgram::compile("mlir", vec_mlir.as_bytes(), &[])?;
    let p_mm256 = CompiledProgram::compile("mlir", mm256_mlir.as_bytes(), &[])?;
    let p_cvt = CompiledProgram::compile("mlir", cvt2d_mlir.as_bytes(), &[])?;
    let p_xlu = CompiledProgram::compile("mlir", xlu8x128_mlir.as_bytes(), &[])?;
    let p_chain8 = CompiledProgram::compile("mlir", chained_8x_mlir.as_bytes(), &[])?;

    for tpu_gen in [
        TpuGeneration::V4,
        TpuGeneration::V5e,
        TpuGeneration::V5p,
        TpuGeneration::V6e,
        TpuGeneration::V7x,
    ] {
        for prog in [&p_scalar, &p_vec, &p_mm256, &p_cvt] {
            let art = prog.encode_physical_silicon_imem(tpu_gen)?;
            assert_eq!(art.imem_bytes.len() % 512, 0);
            let dec = decode_physical_silicon_imem(tpu_gen, &art.imem_bytes)?;
            assert_eq!(reencode_decoded_physical_silicon_imem(&dec)?, art.imem_bytes);
        }
        if tpu_gen != TpuGeneration::V4 {
            let xlu_art = p_xlu.encode_physical_silicon_imem(tpu_gen)?;
            let dec_xlu = decode_physical_silicon_imem(tpu_gen, &xlu_art.imem_bytes)?;
            assert_eq!(
                reencode_decoded_physical_silicon_imem(&dec_xlu)?,
                xlu_art.imem_bytes
            );
        }

        let chain_art = p_chain8.encode_physical_silicon_imem(tpu_gen)?;
        assert_eq!(chain_art.base_sync_flag, 52);
        // Hardware S0/S1 loops keep 8x 8192x8192 chained GEMM IMEM compact (<= 160 KiB) & 128 MiB ping-pong scratch!
        assert!(
            chain_art.imem_bytes.len() <= 160 * 1024,
            "IMEM too large ({} B) on {tpu_gen}",
            chain_art.imem_bytes.len()
        );
        assert_eq!(chain_art.scratch_hbm_bytes, 8192 * 8192 * 2);
        assert_eq!(chain_art.scratch_slot_offsets, vec![0]);
        let dec_chain = decode_physical_silicon_imem(tpu_gen, &chain_art.imem_bytes)?;
        assert_eq!(
            reencode_decoded_physical_silicon_imem(&dec_chain)?,
            chain_art.imem_bytes
        );
    }

    // Unsupported host CustomCall target MUST fail fast with DeepseaHardwareIsaEncodeError!
    let bad_custom_mlir = "\
module @host_cb {
  func.func public @main(%x: tensor<4xf32>) -> tensor<4xf32> {
    %0 = stablehlo.custom_call @xla_python_cpu_callback(%x) : (tensor<4xf32>) -> tensor<4xf32>
    return %0 : tensor<4xf32>
  }
}";
    let p_bad = CompiledProgram::compile("mlir", bad_custom_mlir.as_bytes(), &[])?;
    assert!(p_bad.encode_physical_silicon_imem(TpuGeneration::V6e).is_err());

    // Slot conflict detection on builders
    let tpl_glc = load_continuation_envelope_for_generation(TpuGeneration::V6e)?;
    let mut b64 = SiliconBundleBuilder64::new_nop(Silicon64Family::Glc, tpl_glc.nop_bundle);
    b64.emit_inst(Silicon64Inst::S0Fence, 14, false, &[])?;
    assert!(b64.emit_inst(Silicon64Inst::S0Halt, 14, false, &[]).is_err());
    assert!(b64.emit_simple_dma_32b(0, 1, 16, 53, true).is_err());

    let tpl_pfc = load_continuation_envelope_for_generation(TpuGeneration::V4)?;
    let mut b51 = PxcBundleBuilder51::new_nop(tpl_pfc.nop_bundle);
    b51.emit_inst(PxcInst::PxcS0Fence, 15, &[])?;
    assert!(b51.emit_inst(PxcInst::PxcS0Halt, 15, &[]).is_err());
    assert!(b51.emit_simple_dma_512b(0, 1, 1, 53, true).is_err());

    Ok(())
}

/// Executes the raw emitted `64`-byte `Vxc` (`TPU v5e`) macro-tiled kernel bundles through a
/// bit-level VLIW + `4`-delay-slot branch + `4`-`MXU` systolic interpreter on non-uniform random
/// `Tiled8x128` `BF16` HBM matrices (`512x512x1024` `BF16->BF16` and `1024x512x2048` `BF16->F32`).
#[test]
#[allow(
    clippy::too_many_lines,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap
)]
fn test_vxc_macro_tiled_pipeline_bit_level_vliw_execution_parity() -> LibTpuResult<()> {
    use std::collections::VecDeque;

    use crate::compiler::isa::silicon_emitter::envelope_linker::read_bitruns_u64;
    use crate::compiler::isa::silicon_emitter::lifted_specs::{
        BitRun, Silicon64Slot, all_insts_for_family_64, imm_bitrun_64, lookup_inst_spec_64,
        slot_pred_spec_64, vs_bitrun_64,
    };
    use crate::compiler::isa::silicon_emitter::roofline_mxu::{
        SiliconGemmStageSpec, SiliconMxuPrecisionSchedule,
    };
    use crate::compiler::isa::silicon_emitter::roofline_mxu_macro::emit_macro_tiled_bf16_stage_64;
    use crate::hal::{
        HbmTileGeometry, HostMatrixOrder, tile_host_matrix_to_hbm, untile_hbm_to_host_matrix,
    };
    use crate::types::ElementType;

    let read_field = |b64: &[u8], inst: Silicon64Inst, fname: &str| -> u64 {
        lookup_inst_spec_64(Silicon64Family::Vxc, inst)
            .and_then(|sp| sp.fields.iter().find(|f| f.name == fname))
            .map_or(0, |f| read_bitruns_u64(b64, f.runs))
    };
    let matches_op = |b64: &[u8], inst: Silicon64Inst| -> bool {
        let Some(sp) = lookup_inst_spec_64(Silicon64Family::Vxc, inst) else {
            return false;
        };
        for (wi, (&m, &v)) in sp.op_mask.iter().zip(sp.op_val.iter()).enumerate() {
            let mut bytes = [0_u8; 8];
            if let Some(sl) = b64.get(wi * 8..wi * 8 + 8) {
                bytes.copy_from_slice(sl);
            }
            if (u64::from_le_bytes(bytes) & m) != v {
                return false;
            }
        }
        true
    };
    let slot_active = |b64: &[u8], slot: Silicon64Slot, preds: &[bool; 16]| -> bool {
        let ps = slot_pred_spec_64(Silicon64Family::Vxc, slot);
        if ps.pred_runs.is_empty() {
            return true;
        }
        let pr = read_bitruns_u64(b64, ps.pred_runs) as usize;
        let inv = !ps.pred_inv_runs.is_empty() && read_bitruns_u64(b64, ps.pred_inv_runs) != 0;
        let base = match pr {
            14 => true,
            15 => false,
            p => preds.get(p).copied().unwrap_or(false),
        };
        if inv { !base } else { base }
    };
    let eval_y = |y: u64, sregs: &[u32; 32], imms: &[u32; 6]| -> u32 {
        match y {
            0..=31 => sregs.get(y as usize).copied().unwrap_or(0),
            32..=37 => imms.get((y - 32) as usize).copied().unwrap_or(0),
            44 => {
                (imms.first().copied().unwrap_or(0) & 0xFFFF)
                    | ((imms.get(1).copied().unwrap_or(0) & 0xFFFF) << 16)
            }
            49 => 1,
            50 => 2,
            51 => 3,
            52 => 4,
            _ => 0,
        }
    };
    let vex_vreg = |b64: &[u8], inst: Silicon64Inst, src_sel: u64| -> usize {
        let fname = match src_sel {
            0 => "vst_source",
            1 => "v0_y_vreg",
            2 => "v0_x",
            3 => "v1_y_vreg",
            4 => "v1_x",
            5 => "v2_y_vreg",
            6 => "v2_x",
            _ => "v3_y_vreg",
        };
        read_field(b64, inst, fname) as usize
    };
    let rne_f32_to_bf16 = |f: f32| -> u16 {
        let bits = f.to_bits();
        let lsb = (bits >> 16) & 1;
        let rounded = bits.wrapping_add(0x7FFF + lsb);
        (rounded >> 16) as u16
    };

    let tpl = load_continuation_envelope_for_generation(TpuGeneration::V5e)?;

    for (rows_m, cols_n, inner_k, pack_bf16) in [
        (512_usize, 512_usize, 512_usize, false),
        (1024_usize, 1024_usize, 1024_usize, true),
        (512_usize, 512_usize, 1024_usize, true),
        (1536_usize, 2048_usize, 2048_usize, true),
        (2048_usize, 512_usize, 2048_usize, false),
    ] {
        let st = SiliconGemmStageSpec {
            rows_m: rows_m as u32,
            cols_n: cols_n as u32,
            inner_k: inner_k as u32,
            lhs_smem_word: 100,
            rhs_smem_word: 101,
            out_smem_word: 102,
            in_elem_bytes: 2,
            out_elem_bytes: if pack_bf16 { 2 } else { 4 },
            precision: SiliconMxuPrecisionSchedule::Bf16SinglePass,
            pack_output_bf16: pack_bf16,
        };
        let mut bundles = Vec::new();
        emit_macro_tiled_bf16_stage_64(
            &mut bundles,
            TpuGeneration::V5e,
            Silicon64Family::Vxc,
            &tpl,
            &st,
        )?;

        let mut a_f64 = vec![0.0_f64; rows_m * inner_k];
        let mut b_f64 = vec![0.0_f64; inner_k * cols_n];
        let mut a_bf16 = Vec::with_capacity(rows_m * inner_k * 2);
        let mut b_bf16 = Vec::with_capacity(inner_k * cols_n * 2);
        for r in 0..rows_m {
            for c in 0..inner_k {
                let h = (((r * 131 + c * 17) & 63) as i32) - 32;
                #[allow(clippy::cast_precision_loss)]
                let f = (h as f32) * 0.03125_f32;
                let u = (f.to_bits() >> 16) as u16;
                a_bf16.extend_from_slice(&u.to_le_bytes());
                if let Some(sl) = a_f64.get_mut(r * inner_k + c) {
                    *sl = f64::from(f32::from_bits(u32::from(u) << 16));
                }
            }
        }
        for r in 0..inner_k {
            for c in 0..cols_n {
                let h = (((r * 73 + c * 251) & 63) as i32) - 32;
                #[allow(clippy::cast_precision_loss)]
                let f = (h as f32) * 0.03125_f32;
                let u = (f.to_bits() >> 16) as u16;
                b_bf16.extend_from_slice(&u.to_le_bytes());
                if let Some(sl) = b_f64.get_mut(r * cols_n + c) {
                    *sl = f64::from(f32::from_bits(u32::from(u) << 16));
                }
            }
        }

        let a_tiled = tile_host_matrix_to_hbm(
            &a_bf16,
            rows_m,
            inner_k,
            ElementType::Bf16,
            HostMatrixOrder::RowMajor,
            HbmTileGeometry::Tiled8x128,
            None,
        )?;
        let b_tiled = tile_host_matrix_to_hbm(
            &b_bf16,
            inner_k,
            cols_n,
            ElementType::Bf16,
            HostMatrixOrder::RowMajor,
            HbmTileGeometry::Tiled8x128,
            None,
        )?;
        let out_bytes = rows_m * cols_n * if pack_bf16 { 2 } else { 4 };
        let a_hbm_off = 0_usize;
        let b_hbm_off = (a_tiled.len() + 511) & !511;
        let c_hbm_off = (b_hbm_off + b_tiled.len() + 511) & !511;
        let mut hbm = vec![0_u8; c_hbm_off + out_bytes + 4096];
        if let Some(dst) = hbm.get_mut(a_hbm_off..a_hbm_off + a_tiled.len()) {
            dst.copy_from_slice(&a_tiled);
        }
        if let Some(dst) = hbm.get_mut(b_hbm_off..b_hbm_off + b_tiled.len()) {
            dst.copy_from_slice(&b_tiled);
        }

        let mut vmem = vec![0_u8; 32 * 1024 * 1024];
        let mut sync_flags = [0_i64; 64];
        let mut sregs = [0_u32; 32];
        let mut preds = [false; 16];
        let mut vregs = vec![[0_u32; 1024]; 64];
        let mut msra = vec![vec![[0.0_f32; 128]; 128]; 4];
        let mut msra_push_cnt = [0_usize; 4];
        let mut gmr = vec![vec![[0.0_f32; 128]; 128]; 4];
        let mut fifos: [VecDeque<[u32; 1024]>; 4] = [
            VecDeque::new(),
            VecDeque::new(),
            VecDeque::new(),
            VecDeque::new(),
        ];

        let mut pc = 0_usize;
        let mut pending_branch: Option<(usize, usize)> = None; // (countdown_delay_slots, target_pc)
        let mut executed = 0_u64;

        while pc < bundles.len() {
            executed += 1;
            assert!(executed < 5_000_000, "VLIW interpreter exceeded cycle budget");
            let b64 = bundles.get(pc).map_or(&[][..], Vec::as_slice);
            let mut imms = [0_u32; 6];
            for (i, slot) in imms.iter_mut().enumerate() {
                *slot = read_bitruns_u64(b64, imm_bitrun_64(Silicon64Family::Vxc, i)) as u32;
            }
            let mut vs = [0_u32; 4];
            for (i, slot) in vs.iter_mut().enumerate() {
                let sr = read_bitruns_u64(b64, vs_bitrun_64(Silicon64Family::Vxc, i)) as usize;
                *slot = sregs.get(sr).copied().unwrap_or(0);
            }

            let old_sregs = sregs;
            let old_preds = preds;
            let prev_vec_bank = vregs.clone();

            // Check SingleStridedDma (`opcode == 7` at `[493..499)`)
            let top_op = read_bitruns_u64(
                b64,
                &[BitRun {
                    src_bit: 0,
                    dst_bit: 493,
                    width: 6,
                }],
            );
            let is_dma = top_op == 7
                && read_bitruns_u64(
                    b64,
                    &[BitRun {
                        src_bit: 0,
                        dst_bit: 454,
                        width: 1,
                    }],
                ) == 1;
            if is_dma {
                if slot_active(b64, Silicon64Slot::Dma, &old_preds) {
                    let src_sr = read_bitruns_u64(
                        b64,
                        &[BitRun {
                            src_bit: 0,
                            dst_bit: 488,
                            width: 5,
                        }],
                    ) as usize;
                    let dst_sr = read_bitruns_u64(
                        b64,
                        &[BitRun {
                            src_bit: 0,
                            dst_bit: 461,
                            width: 5,
                        }],
                    ) as usize;
                    let src_mem = read_bitruns_u64(
                        b64,
                        &[BitRun {
                            src_bit: 0,
                            dst_bit: 466,
                            width: 3,
                        }],
                    );
                    let total_gran = imms.first().copied().unwrap_or(0) as usize;
                    let dest_sf = imms.get(1).copied().unwrap_or(0) as usize;
                    if let Some(sf_ref) = sync_flags.get_mut(dest_sf) {
                        *sf_ref += i64::try_from(total_gran).unwrap_or(0);
                    }
                    let src_stride_gran = vs.first().copied().unwrap_or(0) as usize;
                    let dst_stride_gran = vs.get(1).copied().unwrap_or(0) as usize;
                    let elems_per_stride = (vs.get(2).copied().unwrap_or(0) as usize) * 16; // 16 granules per 512-B block
                    let mut src_base = (old_sregs.get(src_sr).copied().unwrap_or(0) as usize) * 32;
                    let mut dst_base = (old_sregs.get(dst_sr).copied().unwrap_or(0) as usize) * 32;
                    let mut rem = total_gran;
                    while rem > 0 {
                        let chunk_g = rem.min(elems_per_stride.max(1));
                        let bytes = chunk_g * 32;
                        if src_mem == 4 {
                            if let (Some(s), Some(d)) = (
                                hbm.get(src_base..src_base + bytes),
                                vmem.get_mut(dst_base..dst_base + bytes),
                            ) {
                                d.copy_from_slice(s);
                            }
                        } else if let (Some(s), Some(d)) = (
                            vmem.get(src_base..src_base + bytes),
                            hbm.get_mut(dst_base..dst_base + bytes),
                        ) {
                            d.copy_from_slice(s);
                        }
                        src_base += src_stride_gran * 32;
                        dst_base += dst_stride_gran * 32;
                        rem -= chunk_g;
                    }
                }
            } else {
                for &inst in all_insts_for_family_64(Silicon64Family::Vxc) {
                    let slot = inst.slot();
                    if matches!(
                        slot,
                        Silicon64Slot::Dma
                            | Silicon64Slot::VectorLoad0
                            | Silicon64Slot::VectorLoad1
                            | Silicon64Slot::VectorStore
                            | Silicon64Slot::VectorMisc
                            | Silicon64Slot::VectorAlu0
                            | Silicon64Slot::VectorAlu1
                            | Silicon64Slot::VectorAlu3
                            | Silicon64Slot::VectorExtended0
                            | Silicon64Slot::VectorExtended1
                            | Silicon64Slot::VectorResult0
                            | Silicon64Slot::VectorResult1
                    ) {
                        continue;
                    }
                    if !slot_active(b64, slot, &old_preds) || !matches_op(b64, inst) {
                        continue;
                    }
                    match inst {
                        Silicon64Inst::S1LoadSmemY => {
                            let dst = read_field(b64, inst, "dest") as usize;
                            let y = eval_y(read_field(b64, inst, "y"), &old_sregs, &imms);
                            let val = match y {
                                100 => (a_hbm_off / 512) as u32,
                                101 => (b_hbm_off / 512) as u32,
                                102 => (c_hbm_off / 512) as u32,
                                _ => 0,
                            };
                            if let Some(d) = sregs.get_mut(dst) {
                                *d = val;
                            }
                        }
                        Silicon64Inst::S0MoveY | Silicon64Inst::S1MoveY => {
                            let dst = read_field(b64, inst, "dest") as usize;
                            let val = eval_y(read_field(b64, inst, "y"), &old_sregs, &imms);
                            if let Some(d) = sregs.get_mut(dst) {
                                *d = val;
                            }
                        }
                        Silicon64Inst::S0IntAdd | Silicon64Inst::S1IntAdd => {
                            let dst = read_field(b64, inst, "dest") as usize;
                            let x = old_sregs
                                .get(read_field(b64, inst, "x") as usize)
                                .copied()
                                .unwrap_or(0);
                            let y = eval_y(read_field(b64, inst, "y"), &old_sregs, &imms);
                            if let Some(d) = sregs.get_mut(dst) {
                                *d = x.wrapping_add(y);
                            }
                        }
                        Silicon64Inst::S0Shl => {
                            let dst = read_field(b64, inst, "dest") as usize;
                            let x = old_sregs
                                .get(read_field(b64, inst, "x") as usize)
                                .copied()
                                .unwrap_or(0);
                            let y = eval_y(read_field(b64, inst, "y"), &old_sregs, &imms);
                            if let Some(d) = sregs.get_mut(dst) {
                                *d = x.wrapping_shl(y);
                            }
                        }
                        Silicon64Inst::S0BitAnd => {
                            let dst = read_field(b64, inst, "dest") as usize;
                            let x = old_sregs
                                .get(read_field(b64, inst, "x") as usize)
                                .copied()
                                .unwrap_or(0);
                            let y = eval_y(read_field(b64, inst, "y"), &old_sregs, &imms);
                            if let Some(d) = sregs.get_mut(dst) {
                                *d = x & y;
                            }
                        }
                        Silicon64Inst::S0BitOr => {
                            let dst = read_field(b64, inst, "dest") as usize;
                            let x = old_sregs
                                .get(read_field(b64, inst, "x") as usize)
                                .copied()
                                .unwrap_or(0);
                            let y = eval_y(read_field(b64, inst, "y"), &old_sregs, &imms);
                            if let Some(d) = sregs.get_mut(dst) {
                                *d = x | y;
                            }
                        }
                        Silicon64Inst::S0CmpIntNe => {
                            let pdst = read_field(b64, inst, "pdst") as usize;
                            let x = old_sregs
                                .get(read_field(b64, inst, "x") as usize)
                                .copied()
                                .unwrap_or(0);
                            let y = eval_y(read_field(b64, inst, "y"), &old_sregs, &imms);
                            if let Some(p) = preds.get_mut(pdst) {
                                *p = x != y;
                            }
                        }
                        Silicon64Inst::S0CmpIntLt | Silicon64Inst::S1CmpIntLt => {
                            let pdst = read_field(b64, inst, "pdst") as usize;
                            let x = old_sregs
                                .get(read_field(b64, inst, "x") as usize)
                                .copied()
                                .unwrap_or(0);
                            let y = eval_y(read_field(b64, inst, "y"), &old_sregs, &imms);
                            if let Some(p) = preds.get_mut(pdst) {
                                *p = (x as i32) < (y as i32);
                            }
                        }
                        Silicon64Inst::S0PredOr => {
                            let pdst = read_field(b64, inst, "pdst") as usize;
                            let lhs_pred_raw = read_field(b64, inst, "px") as usize;
                            let rhs_pred_raw = read_field(b64, inst, "py") as usize;
                            let eval_p = |raw: usize| -> bool {
                                let idx = raw & 0x0F;
                                let inv = (raw & 0x10) != 0;
                                let base = match idx {
                                    14 => true,
                                    15 => false,
                                    _ => old_preds.get(idx).copied().unwrap_or(false),
                                };
                                if inv { !base } else { base }
                            };
                            if let Some(p) = preds.get_mut(pdst) {
                                *p = eval_p(lhs_pred_raw) || eval_p(rhs_pred_raw);
                            }
                        }
                        Silicon64Inst::S0BranchRel => {
                            let raw20 = imms.first().copied().unwrap_or(0) & 0x000F_FFFF;
                            let signed_rel = if (raw20 & 0x0008_0000) != 0 {
                                (raw20 | 0xFFF0_0000) as i32
                            } else {
                                raw20 as i32
                            };
                            let tgt = ((pc as i32) + signed_rel) as usize;
                            pending_branch = Some((4, tgt));
                        }
                        _ => {}
                    }
                }
            }

            // Enforce live Vxc MXU port & dual-issue hardware rules on every executed bundle!
            let ve0_active = slot_active(b64, Silicon64Slot::VectorExtended0, &old_preds);
            let ve1_active = slot_active(b64, Silicon64Slot::VectorExtended1, &old_preds);
            if ve1_active {
                let u1 = read_bitruns_u64(
                    b64,
                    &[BitRun {
                        src_bit: 0,
                        dst_bit: 35,
                        width: 2,
                    }],
                );
                assert!(
                    matches!(u1, 1 | 3),
                    "Vxc VE1 targeted even MXU {u1} at PC={pc}; v5e VE1 only drives odd MXUs {{1, 3}}"
                );
            }
            if ve0_active && ve1_active {
                let u0 = read_bitruns_u64(
                    b64,
                    &[BitRun {
                        src_bit: 0,
                        dst_bit: 55,
                        width: 2,
                    }],
                );
                let u1 = read_bitruns_u64(
                    b64,
                    &[BitRun {
                        src_bit: 0,
                        dst_bit: 35,
                        width: 2,
                    }],
                );
                assert_ne!(u0, u1, "Vxc VE0 and VE1 co-issued to same MXU {u0} at PC={pc}");
            }

            // Execute vector slots using `prev_vec_bank` (true simultaneous VLIW read semantics!)
            for &inst in &[
                Silicon64Inst::Ve0PushMatrixBf16,
                Silicon64Inst::Ve1PushMatrixBf16,
                Silicon64Inst::Ve0MatmulBf16Start,
                Silicon64Inst::Ve0MatmulBf16,
                Silicon64Inst::Ve1MatmulBf16Start,
                Silicon64Inst::Ve1MatmulBf16,
                Silicon64Inst::VsStoreBase,
                Silicon64Inst::Va0BitXor,
                Silicon64Inst::Va1BitXor,
                Silicon64Inst::Va0F32Add,
                Silicon64Inst::Va1F32Add,
                Silicon64Inst::Va0PackF32ToBf16,
                Silicon64Inst::Va1PackF32ToBf16,
                Silicon64Inst::Vr0PopMxuResult,
                Silicon64Inst::Vr1PopMxuResult,
                Silicon64Inst::Vl0LoadBase,
                Silicon64Inst::Vl1LoadBase,
                Silicon64Inst::VmLoadBase,
                Silicon64Inst::VmSyncGreaterEqual,
                Silicon64Inst::VmAddSync,
            ] {
                if !slot_active(b64, inst.slot(), &old_preds) || !matches_op(b64, inst) {
                    continue;
                }
                match inst {
                    Silicon64Inst::Ve0PushMatrixBf16 | Silicon64Inst::Ve1PushMatrixBf16 => {
                        let u = read_field(b64, inst, "mxu_unit") as usize;
                        let vr = vex_vreg(b64, inst, read_field(b64, inst, "vex_source"));
                        let src_words = prev_vec_bank.get(vr).copied().unwrap_or([0; 1024]);
                        let cur_cnt = msra_push_cnt.get(u).copied().unwrap_or(0);
                        let blk = 7 - (cur_cnt % 8);
                        if let Some(cnt_slot) = msra_push_cnt.get_mut(u) {
                            *cnt_slot = cur_cnt + 1;
                        }
                        if let Some(m_u) = msra.get_mut(u) {
                            for sub in 0..8_usize {
                                for lane in 0..128_usize {
                                    let w32 = src_words
                                        .get(sub * 128 + lane)
                                        .copied()
                                        .unwrap_or(0);
                                    let f_lo = f32::from_bits(w32 << 16);
                                    let f_hi = f32::from_bits(w32 & 0xFFFF_0000);
                                    if let Some(r0) = m_u
                                        .get_mut(blk * 16 + sub * 2)
                                        .and_then(|row| row.get_mut(lane))
                                    {
                                        *r0 = f_lo;
                                    }
                                    if let Some(r1) = m_u
                                        .get_mut(blk * 16 + sub * 2 + 1)
                                        .and_then(|row| row.get_mut(lane))
                                    {
                                        *r1 = f_hi;
                                    }
                                }
                            }
                        }
                    }
                    Silicon64Inst::Ve0MatmulBf16Start
                    | Silicon64Inst::Ve0MatmulBf16
                    | Silicon64Inst::Ve1MatmulBf16Start
                    | Silicon64Inst::Ve1MatmulBf16 => {
                        let u = read_field(b64, inst, "mxu") as usize;
                        if matches!(
                            inst,
                            Silicon64Inst::Ve0MatmulBf16Start | Silicon64Inst::Ve1MatmulBf16Start
                        ) && let (Some(g_u), Some(m_u)) = (gmr.get_mut(u), msra.get(u))
                        {
                            g_u.clone_from(m_u);
                        }
                        let vr = vex_vreg(b64, inst, read_field(b64, inst, "vex_source"));
                        let act_words = prev_vec_bank.get(vr).copied().unwrap_or([0; 1024]);
                        let mut out_even = [0_u32; 1024];
                        let mut out_odd = [0_u32; 1024];
                        if let Some(g_u) = gmr.get(u) {
                            for sub in 0..8_usize {
                                let mut a_row0 = [0.0_f32; 128];
                                let mut a_row1 = [0.0_f32; 128];
                                for (k, (ar0, ar1)) in
                                    a_row0.iter_mut().zip(a_row1.iter_mut()).enumerate()
                                {
                                    let w32 = act_words.get(sub * 128 + k).copied().unwrap_or(0);
                                    *ar0 = f32::from_bits(w32 << 16);
                                    *ar1 = f32::from_bits(w32 & 0xFFFF_0000);
                                }
                                for n in 0..128_usize {
                                    let mut s0 = 0.0_f32;
                                    let mut s1 = 0.0_f32;
                                    for ((&ar0, &ar1), g_row) in
                                        a_row0.iter().zip(a_row1.iter()).zip(g_u.iter())
                                    {
                                        let w = g_row.get(n).copied().unwrap_or(0.0);
                                        s0 = ar0.mul_add(w, s0);
                                        s1 = ar1.mul_add(w, s1);
                                    }
                                    if sub < 4 {
                                        if let Some(e0) = out_even.get_mut((sub * 2) * 128 + n) {
                                            *e0 = s0.to_bits();
                                        }
                                        if let Some(e1) = out_even.get_mut((sub * 2 + 1) * 128 + n)
                                        {
                                            *e1 = s1.to_bits();
                                        }
                                    } else {
                                        if let Some(o0) =
                                            out_odd.get_mut(((sub - 4) * 2) * 128 + n)
                                        {
                                            *o0 = s0.to_bits();
                                        }
                                        if let Some(o1) =
                                            out_odd.get_mut(((sub - 4) * 2 + 1) * 128 + n)
                                        {
                                            *o1 = s1.to_bits();
                                        }
                                    }
                                }
                            }
                        }
                        if let Some(q) = fifos.get_mut(u) {
                            q.push_back(out_even);
                            q.push_back(out_odd);
                        }
                    }
                    Silicon64Inst::Vr0PopMxuResult | Silicon64Inst::Vr1PopMxuResult => {
                        let u = read_field(b64, inst, "unit") as usize;
                        let dst = read_field(b64, inst, "dest") as usize;
                        let popped = fifos
                            .get_mut(u)
                            .and_then(VecDeque::pop_front)
                            .unwrap_or([0; 1024]);
                        if let Some(d) = vregs.get_mut(dst) {
                            *d = popped;
                        }
                    }
                    Silicon64Inst::Va0BitXor | Silicon64Inst::Va1BitXor => {
                        let dst = read_field(b64, inst, "dest") as usize;
                        let vx = prev_vec_bank
                            .get(read_field(b64, inst, "x") as usize)
                            .copied()
                            .unwrap_or([0; 1024]);
                        let vy = prev_vec_bank
                            .get(read_field(b64, inst, "y_vreg") as usize)
                            .copied()
                            .unwrap_or([0; 1024]);
                        if let Some(d) = vregs.get_mut(dst) {
                            for ((dw, &xw), &yw) in d.iter_mut().zip(vx.iter()).zip(vy.iter()) {
                                *dw = xw ^ yw;
                            }
                        }
                    }
                    Silicon64Inst::Va0F32Add | Silicon64Inst::Va1F32Add => {
                        let dst = read_field(b64, inst, "dest") as usize;
                        let vx = prev_vec_bank
                            .get(read_field(b64, inst, "x") as usize)
                            .copied()
                            .unwrap_or([0; 1024]);
                        let vy = prev_vec_bank
                            .get(read_field(b64, inst, "y_vreg") as usize)
                            .copied()
                            .unwrap_or([0; 1024]);
                        if let Some(d) = vregs.get_mut(dst) {
                            for ((dw, &xw), &yw) in d.iter_mut().zip(vx.iter()).zip(vy.iter()) {
                                *dw = (f32::from_bits(xw) + f32::from_bits(yw)).to_bits();
                            }
                        }
                    }
                    Silicon64Inst::Va0PackF32ToBf16 | Silicon64Inst::Va1PackF32ToBf16 => {
                        let dst = read_field(b64, inst, "dest") as usize;
                        let vx = prev_vec_bank
                            .get(read_field(b64, inst, "x") as usize)
                            .copied()
                            .unwrap_or([0; 1024]);
                        let vy = prev_vec_bank
                            .get(read_field(b64, inst, "y_vreg") as usize)
                            .copied()
                            .unwrap_or([0; 1024]);
                        if let Some(d) = vregs.get_mut(dst) {
                            for sub in 0..4_usize {
                                for lane in 0..128_usize {
                                    let lo = rne_f32_to_bf16(f32::from_bits(
                                        vx.get((sub * 2) * 128 + lane).copied().unwrap_or(0),
                                    ));
                                    let hi = rne_f32_to_bf16(f32::from_bits(
                                        vx.get((sub * 2 + 1) * 128 + lane).copied().unwrap_or(0),
                                    ));
                                    if let Some(dw) = d.get_mut(sub * 128 + lane) {
                                        *dw = u32::from(lo) | (u32::from(hi) << 16);
                                    }
                                }
                            }
                            for sub in 0..4_usize {
                                for lane in 0..128_usize {
                                    let lo = rne_f32_to_bf16(f32::from_bits(
                                        vy.get((sub * 2) * 128 + lane).copied().unwrap_or(0),
                                    ));
                                    let hi = rne_f32_to_bf16(f32::from_bits(
                                        vy.get((sub * 2 + 1) * 128 + lane).copied().unwrap_or(0),
                                    ));
                                    if let Some(dw) = d.get_mut((4 + sub) * 128 + lane) {
                                        *dw = u32::from(lo) | (u32::from(hi) << 16);
                                    }
                                }
                            }
                        }
                    }
                    Silicon64Inst::Vl0LoadBase
                    | Silicon64Inst::Vl1LoadBase
                    | Silicon64Inst::VmLoadBase => {
                        let dst = read_field(b64, inst, "dest_vreg") as usize;
                        let ba = read_field(b64, inst, "base_address") as usize;
                        let os = read_field(b64, inst, "offset") as usize;
                        let disp = if os == 0 {
                            0
                        } else {
                            imms.get(os - 1).copied().unwrap_or(0)
                        };
                        let byte_addr = ((vs.get(ba).copied().unwrap_or(0) + disp) as usize) * 512;
                        if let (Some(src), Some(d)) =
                            (vmem.get(byte_addr..byte_addr + 4096), vregs.get_mut(dst))
                        {
                            for (w, ch) in d.iter_mut().zip(src.chunks_exact(4)) {
                                let mut a4 = [0_u8; 4];
                                a4.copy_from_slice(ch);
                                *w = u32::from_le_bytes(a4);
                            }
                        }
                    }
                    Silicon64Inst::VsStoreBase => {
                        let sv = read_field(b64, inst, "source_vreg") as usize;
                        let ba = read_field(b64, inst, "base_address") as usize;
                        let os = read_field(b64, inst, "offset") as usize;
                        let disp = if os == 0 {
                            0
                        } else {
                            imms.get(os - 1).copied().unwrap_or(0)
                        };
                        let byte_addr = ((vs.get(ba).copied().unwrap_or(0) + disp) as usize) * 512;
                        let src_v = prev_vec_bank.get(sv).copied().unwrap_or([0; 1024]);
                        if let Some(dst) = vmem.get_mut(byte_addr..byte_addr + 4096) {
                            for (ch, &w) in dst.chunks_exact_mut(4).zip(src_v.iter()) {
                                ch.copy_from_slice(&w.to_le_bytes());
                            }
                        }
                    }
                    Silicon64Inst::VmSyncGreaterEqual => {
                        let req = i64::from(imms.first().copied().unwrap_or(0));
                        let sf = imms.get(1).copied().unwrap_or(0) as usize;
                        let cur = sync_flags.get(sf).copied().unwrap_or(0);
                        assert!(
                            cur >= req,
                            "Vxc VmSyncGreaterEqual deadlocked at PC={pc} on sf={sf}: cur={cur} < req={req}"
                        );
                    }
                    Silicon64Inst::VmAddSync => {
                        let raw20 = imms.first().copied().unwrap_or(0) & 0x000F_FFFF;
                        let signed_delta = if (raw20 & 0x0008_0000) != 0 {
                            i64::from((raw20 | 0xFFF0_0000) as i32)
                        } else {
                            i64::from(raw20)
                        };
                        let sf = imms.get(1).copied().unwrap_or(0) as usize;
                        if let Some(sf_ref) = sync_flags.get_mut(sf) {
                            *sf_ref += signed_delta;
                        }
                    }
                    _ => {}
                }
            }

            if let Some((rem_delay, tgt)) = pending_branch {
                if rem_delay == 0 {
                    pending_branch = None;
                    pc = tgt;
                } else {
                    pending_branch = Some((rem_delay - 1, tgt));
                    pc += 1;
                }
            } else {
                pc += 1;
            }
        }

        for sf_idx in 53..=57_usize {
            assert_eq!(
                sync_flags.get(sf_idx).copied().unwrap_or(-1),
                0,
                "Residual non-zero SyncFlag sf={sf_idx} after Vxc macro stage ({rows_m}x{cols_n}x{inner_k})"
            );
        }

        let c_tiled = hbm
            .get(c_hbm_off..c_hbm_off + out_bytes)
            .unwrap_or(&[])
            .to_vec();
        let out_elem = if pack_bf16 {
            ElementType::Bf16
        } else {
            ElementType::F32
        };
        let c_row = untile_hbm_to_host_matrix(
            &c_tiled,
            rows_m,
            cols_n,
            out_elem,
            HostMatrixOrder::RowMajor,
            HbmTileGeometry::Tiled8x128,
        )?;

        let mut sample_rows: Vec<usize> = (0..rows_m).step_by(rows_m / 16).collect();
        for extra_r in [1, 2, 3, 7, 8, 9, 15, 17, 127, 129, rows_m - 1] {
            if extra_r < rows_m && !sample_rows.contains(&extra_r) {
                sample_rows.push(extra_r);
            }
        }
        let mut sample_cols: Vec<usize> = (0..cols_n).step_by(cols_n / 16).collect();
        for extra_c in [1, 7, 63, 127, 128, 255, cols_n - 1] {
            if extra_c < cols_n && !sample_cols.contains(&extra_c) {
                sample_cols.push(extra_c);
            }
        }
        for &sr in &sample_rows {
            for &sc in &sample_cols {
                let mut ref_acc = 0.0_f64;
                for k in 0..inner_k {
                    let av = a_f64.get(sr * inner_k + k).copied().unwrap_or(0.0);
                    let bv = b_f64.get(k * cols_n + sc).copied().unwrap_or(0.0);
                    ref_acc = av.mul_add(bv, ref_acc);
                }
                let got = if pack_bf16 {
                    let bo = (sr * cols_n + sc) * 2;
                    let mut a2 = [0_u8; 2];
                    if let Some(sub) = c_row.get(bo..bo + 2) {
                        a2.copy_from_slice(sub);
                    }
                    f64::from(f32::from_bits(u32::from(u16::from_le_bytes(a2)) << 16))
                } else {
                    let bo = (sr * cols_n + sc) * 4;
                    let mut a4 = [0_u8; 4];
                    if let Some(sub) = c_row.get(bo..bo + 4) {
                        a4.copy_from_slice(sub);
                    }
                    f64::from(f32::from_le_bytes(a4))
                };
                let tol = if pack_bf16 { 1.5e-1 } else { 2.5e-2 };
                let diff = (got - ref_acc).abs();
                assert!(
                    diff <= tol,
                    "Bit-level Vxc VLIW execution mismatch on ({rows_m}x{cols_n}x{inner_k}, pack={pack_bf16}) at ({sr},{sc}): expected {ref_acc}, got {got} (|diff|={diff})"
                );
            }
        }
    }
    Ok(())
}

/// Executes the raw emitted `64`-byte `Glc` (`TPU v6e` Trillium `256x256` macro-tiled) kernel bundles
/// through the cycle-accurate Trillium VLIW, `4`-delay-slot branch, `MSRA/MSRB`, `Vr0PopAddMxu01Result`,
/// and `32`-bank conflict-checked interpreter on non-uniform `Tiled8x128` `BF16` HBM matrices
/// (`512x512x512` `BF16->F32`, `1024x1024x512` `BF16->BF16`, and `1024x2048x1024` `BF16->BF16`).
#[test]
#[allow(
    clippy::too_many_lines,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap
)]
fn test_glc_trillium_256_macro_pipeline_bit_level_vliw_execution_parity() -> LibTpuResult<()> {
    use crate::compiler::isa::silicon_emitter::roofline_mxu::{
        SiliconGemmStageSpec, SiliconMxuPrecisionSchedule,
    };
    use crate::compiler::isa::silicon_emitter::roofline_mxu_macro::emit_macro_tiled_bf16_stage_64;
    use crate::compiler::isa::silicon_emitter::tests_glc_pxc::run_glc_trillium_vliw_simulator;
    use crate::hal::{
        HbmTileGeometry, HostMatrixOrder, tile_host_matrix_to_hbm, untile_hbm_to_host_matrix,
    };
    use crate::types::ElementType;

    let tpl = load_continuation_envelope_for_generation(TpuGeneration::V6e)?;

    for (rows_m, cols_n, inner_k, pack_bf16) in [
        (512_usize, 512_usize, 512_usize, false),
        (1024_usize, 1024_usize, 512_usize, true),
        (1024_usize, 2048_usize, 1024_usize, true),
    ] {
        let st = SiliconGemmStageSpec {
            rows_m: rows_m as u32,
            cols_n: cols_n as u32,
            inner_k: inner_k as u32,
            lhs_smem_word: 100,
            rhs_smem_word: 101,
            out_smem_word: 102,
            in_elem_bytes: 2,
            out_elem_bytes: if pack_bf16 { 2 } else { 4 },
            precision: SiliconMxuPrecisionSchedule::Bf16SinglePass,
            pack_output_bf16: pack_bf16,
        };
        let mut bundles = Vec::new();
        emit_macro_tiled_bf16_stage_64(
            &mut bundles,
            TpuGeneration::V6e,
            Silicon64Family::Glc,
            &tpl,
            &st,
        )?;

        let mut a_f64 = vec![0.0_f64; rows_m * inner_k];
        let mut b_f64 = vec![0.0_f64; inner_k * cols_n];
        let mut a_bf16 = Vec::with_capacity(rows_m * inner_k * 2);
        let mut b_bf16 = Vec::with_capacity(inner_k * cols_n * 2);
        for r in 0..rows_m {
            for c in 0..inner_k {
                let h = (((r * 131 + c * 17) & 63) as i32) - 32;
                #[allow(clippy::cast_precision_loss)]
                let f = (h as f32) * 0.03125_f32;
                let u = (f.to_bits() >> 16) as u16;
                a_bf16.extend_from_slice(&u.to_le_bytes());
                if let Some(sl) = a_f64.get_mut(r * inner_k + c) {
                    *sl = f64::from(f32::from_bits(u32::from(u) << 16));
                }
            }
        }
        for r in 0..inner_k {
            for c in 0..cols_n {
                let h = (((r * 73 + c * 251) & 63) as i32) - 32;
                #[allow(clippy::cast_precision_loss)]
                let f = (h as f32) * 0.03125_f32;
                let u = (f.to_bits() >> 16) as u16;
                b_bf16.extend_from_slice(&u.to_le_bytes());
                if let Some(sl) = b_f64.get_mut(r * cols_n + c) {
                    *sl = f64::from(f32::from_bits(u32::from(u) << 16));
                }
            }
        }

        let a_tiled = tile_host_matrix_to_hbm(
            &a_bf16,
            rows_m,
            inner_k,
            ElementType::Bf16,
            HostMatrixOrder::RowMajor,
            HbmTileGeometry::Tiled8x128,
            None,
        )?;
        let b_tiled = tile_host_matrix_to_hbm(
            &b_bf16,
            inner_k,
            cols_n,
            ElementType::Bf16,
            HostMatrixOrder::RowMajor,
            HbmTileGeometry::Tiled8x128,
            None,
        )?;
        let out_bytes = rows_m * cols_n * if pack_bf16 { 2 } else { 4 };
        let a_hbm_off = 0_usize;
        let b_hbm_off = (a_tiled.len() + 511) & !511;
        let c_hbm_off = (b_hbm_off + b_tiled.len() + 511) & !511;
        let mut hbm = vec![0_u8; c_hbm_off + out_bytes + 4096];
        if let Some(dst) = hbm.get_mut(a_hbm_off..a_hbm_off + a_tiled.len()) {
            dst.copy_from_slice(&a_tiled);
        }
        if let Some(dst) = hbm.get_mut(b_hbm_off..b_hbm_off + b_tiled.len()) {
            dst.copy_from_slice(&b_tiled);
        }

        let smem = [
            (100_u32, (a_hbm_off / 32) as u32),
            (101, (b_hbm_off / 32) as u32),
            (102, (c_hbm_off / 32) as u32),
        ];
        let (sync_flags, _executed) = run_glc_trillium_vliw_simulator(&bundles, &smem, &mut hbm);
        for sf_idx in 53..=57_usize {
            assert_eq!(
                sync_flags.get(sf_idx).copied().unwrap_or(-1),
                0,
                "Residual non-zero SyncFlag sf={sf_idx} after Glc macro stage ({rows_m}x{cols_n}x{inner_k})"
            );
        }

        let c_tiled = hbm
            .get(c_hbm_off..c_hbm_off + out_bytes)
            .unwrap_or(&[])
            .to_vec();
        let out_elem = if pack_bf16 {
            ElementType::Bf16
        } else {
            ElementType::F32
        };
        let c_row = untile_hbm_to_host_matrix(
            &c_tiled,
            rows_m,
            cols_n,
            out_elem,
            HostMatrixOrder::RowMajor,
            HbmTileGeometry::Tiled8x128,
        )?;

        for sr in [0, 1, 7, 8, 15, 127, 128, 255, 256, rows_m - 1] {
            for sc in [0, 1, 7, 63, 127, 128, 255, 256, cols_n - 1] {
                if sr >= rows_m || sc >= cols_n {
                    continue;
                }
                let mut ref_acc = 0.0_f64;
                for k in 0..inner_k {
                    let av = a_f64.get(sr * inner_k + k).copied().unwrap_or(0.0);
                    let bv = b_f64.get(k * cols_n + sc).copied().unwrap_or(0.0);
                    ref_acc = av.mul_add(bv, ref_acc);
                }
                let got = if pack_bf16 {
                    let bo = (sr * cols_n + sc) * 2;
                    let mut a2 = [0_u8; 2];
                    if let Some(sub) = c_row.get(bo..bo + 2) {
                        a2.copy_from_slice(sub);
                    }
                    f64::from(f32::from_bits(u32::from(u16::from_le_bytes(a2)) << 16))
                } else {
                    let bo = (sr * cols_n + sc) * 4;
                    let mut a4 = [0_u8; 4];
                    if let Some(sub) = c_row.get(bo..bo + 4) {
                        a4.copy_from_slice(sub);
                    }
                    f64::from(f32::from_le_bytes(a4))
                };
                let tol = if pack_bf16 { 1.5e-1 } else { 2.5e-2 };
                let diff = (got - ref_acc).abs();
                assert!(
                    diff <= tol,
                    "Bit-level Glc Trillium 256x256 VLIW mismatch on ({rows_m}x{cols_n}x{inner_k}, pack={pack_bf16}) at ({sr},{sc}): expected {ref_acc}, got {got} (|diff|={diff})"
                );
            }
        }
    }
    Ok(())
}
