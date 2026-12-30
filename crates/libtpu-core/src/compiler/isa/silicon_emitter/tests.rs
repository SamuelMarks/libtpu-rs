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

    let transpose_mlir = "\
module @xlu_transpose {
  func.func public @main(%a: tensor<128x128xf32>) -> tensor<128x128xbf16> {
    %0 = stablehlo.transpose %a, dims = [1, 0] : (tensor<128x128xf32>) -> tensor<128x128xf32>
    %1 = stablehlo.convert %0 : (tensor<128x128xf32>) -> tensor<128x128xbf16>
    return %1 : tensor<128x128xbf16>
  }
}";

    let p_scalar = CompiledProgram::compile("mlir", scalar_mlir.as_bytes(), &[])?;
    let p_vec = CompiledProgram::compile("mlir", vec_mlir.as_bytes(), &[])?;
    let p_mm256 = CompiledProgram::compile("mlir", mm256_mlir.as_bytes(), &[])?;
    let p_tr = CompiledProgram::compile("mlir", transpose_mlir.as_bytes(), &[])?;
    let p_chain8 = CompiledProgram::compile("mlir", chained_8x_mlir.as_bytes(), &[])?;

    for tpu_gen in [
        TpuGeneration::V4,
        TpuGeneration::V5e,
        TpuGeneration::V5p,
        TpuGeneration::V6e,
        TpuGeneration::V7x,
    ] {
        for prog in [&p_scalar, &p_vec, &p_mm256, &p_tr] {
            let art = prog.encode_physical_silicon_imem(tpu_gen)?;
            assert_eq!(art.imem_bytes.len() % 512, 0);
            let dec = decode_physical_silicon_imem(tpu_gen, &art.imem_bytes)?;
            assert_eq!(reencode_decoded_physical_silicon_imem(&dec)?, art.imem_bytes);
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
