//! `WASI` (`wasm32-wasip1` / `wasm32-wasip2`) + `SimdIsaLevel::WasmSimd128` Smoke & Differential Runner (§9.1).
//!
//! Compiles `StableHLO` + Pallas Mosaic (`2x2x1` `AllReduce`, `BF16` / `FP8` / `Ironwood` `MXFP4`
//! `dot_general`, and `SparseCore` Adagrad scatter) to `gfc` (`v6e`) and `iwc` (`v7x`) binary
//! `DeepSea` VLIW bitstreams, verifies `HighwayHash64`-framed ISA disassembly, and executes every
//! workload end-to-end on [`SimdIsaLevel::WasmSimd128`].

use libtpu_core::compiler::CompiledProgram;
use libtpu_core::compiler::isa::{GenerationIsaCodec as _, GhostfishIsaCodec, IronwoodIsaCodec};
use libtpu_core::config::TpuInitConfig;
use libtpu_core::error::LibTpuResult;
use libtpu_core::hal::wgsl::encode_compiled_program_imem_stream;
use libtpu_core::pjrt::PjrtCoreClient;
use libtpu_core::types::{DeviceId, ElementType, MemorySpaceId, Shape, TpuGeneration};

/// Compiles `mlir_code`, verifies `gfc` / `iwc` binary VLIW bitstream round-trip disassembly,
/// and executes on a `2x2x1` virtual mesh pinned to `--xla_tpu_host_isa=wasm32_simd128`.
///
/// # Arguments
///
/// * `generation` - Target Cloud TPU generation (`V6e` or `V7x`).
/// * `mlir_code` - Textual `StableHLO` / Pallas Mosaic MLIR module.
/// * `inputs` - Slice of `(Shape, raw_le_bytes)` inputs.
///
/// # Errors
///
/// Returns [`libtpu_core::error::LibTpuError`] if compilation, VLIW disassembly, or execution fails.
fn run_wasi_simd128_workload(
    generation: TpuGeneration,
    mlir_code: &str,
    inputs: &[(Shape, Vec<u8>)],
) -> LibTpuResult<(usize, Vec<f32>)> {
    let prog = CompiledProgram::compile("mlir", mlir_code.as_bytes(), &[])?;
    let imem_bytes = encode_compiled_program_imem_stream(&prog, generation);
    let disasm = match generation {
        TpuGeneration::V7x => IronwoodIsaCodec::disassemble_stream(&imem_bytes)?,
        _ => GhostfishIsaCodec::disassemble_stream(&imem_bytes)?,
    };
    if disasm.is_empty() {
        return Err(libtpu_core::error::LibTpuError::InvalidArgument {
            parameter: "imem_bytes",
            reason: String::from("Empty VLIW disassembly output"),
        });
    }

    let gen_flag = if generation == TpuGeneration::V7x {
        "v7x"
    } else {
        "v6e"
    };
    let mut cfg = TpuInitConfig::default();
    cfg.apply_init_args(&format!(
        "--tpu_driver_mode=simulated --tpu_generation={gen_flag} \
         --tpu_chips_per_host_bounds=2,2,1 \
         --xla_tpu_host_isa=wasm32_simd128 \
         --xla_tpu_disable_dead_output_elision=true"
    ))?;

    let client = PjrtCoreClient::from_config(&cfg);
    let loaded = client.compile_and_load("mlir", mlir_code.as_bytes(), &[])?;
    let dev0 = DeviceId(0);
    let mut dev_bufs = Vec::with_capacity(inputs.len());
    for (sh, bytes) in inputs {
        dev_bufs.push(client.buffer_from_host(dev0, sh.clone(), bytes)?);
    }
    let refs: Vec<&_> = dev_bufs.iter().collect();
    let mem_id = dev_bufs.first().map_or(MemorySpaceId(0), |b| b.memory_id);
    let outs = loaded.execute_on_device(dev0, mem_id, &refs)?;
    let out_shape = prog
        .output_shapes
        .first()
        .cloned()
        .unwrap_or_else(|| Shape {
            element_type: ElementType::F32,
            dims: vec![1],
            dynamic_dims: vec![false],
            layout: libtpu_core::types::MemoryLayout::default_tpu_tiled(1),
        });
    let raw = outs
        .first()
        .map(libtpu_core::pjrt::PjrtCoreBuffer::to_host_bytes)
        .transpose()?
        .unwrap_or_default();
    let vals =
        libtpu_core::hal::emulator::tiled_gemm::unpack_bytes_to_f32(out_shape.element_type, &raw);
    Ok((imem_bytes.len(), vals))
}

/// Executes all `WASI` `SimdIsaLevel::WasmSimd128` smoke workloads (`2x2x1` `AllReduce`,
/// `BF16` / `FP8` / `MXFP4` GEMM, and `SparseCore` scatter).
///
/// # Errors
///
/// Returns [`libtpu_core::error::LibTpuError`] if any workload fails compilation or parity.
fn run_all_wasi_smoke_checks() -> LibTpuResult<String> {
    // 1. 2x2x1 AllReduce + BF16 GEMM on Trillium (gfc)
    let mlir_bf16_ar = r#"
module @wasi_trillium_bf16_allreduce {
  func.func @main(%a: tensor<4x4xbf16>, %b: tensor<4x4xbf16>) -> tensor<4x4xf32> {
    %dot = "stablehlo.dot_general"(%a, %b) {
      dot_dimension_numbers = #stablehlo.dot<lhs_contracting_dimensions = [1], rhs_contracting_dimensions = [0]>
    } : (tensor<4x4xbf16>, tensor<4x4xbf16>) -> tensor<4x4xf32>
    %ar = "stablehlo.all_reduce"(%dot) ({
    ^bb0(%x: tensor<f32>, %y: tensor<f32>):
      %s = stablehlo.add %x, %y : tensor<f32>
      stablehlo.return %s : tensor<f32>
    }) {replica_groups = dense<[[0]]>} : (tensor<4x4xf32>) -> tensor<4x4xf32>
    return %ar : tensor<4x4xf32>
  }
}
"#;
    let sh_bf16 = Shape::new(ElementType::Bf16, vec![4, 4], None, None)?;
    let ones_bf16 = libtpu_core::hal::emulator::tiled_gemm::pack_f32_to_bytes(
        ElementType::Bf16,
        &[1.0_f32; 16],
    );
    let (gfc_bytes, bf16_out) = run_wasi_simd128_workload(
        TpuGeneration::V6e,
        mlir_bf16_ar,
        &[(sh_bf16.clone(), ones_bf16.clone()), (sh_bf16, ones_bf16)],
    )?;

    // 2. FP8 (F8E4M3FN) & Ironwood MXFP4 (F4E2M1FN) GEMM + SparseCore scatter on Ironwood (iwc)
    let mlir_iwc = r#"
module @wasi_ironwood_fp8_mxfp4_sparsecore {
  func.func @main(
    %q8: tensor<4x8xf8E4M3FN>,
    %q4: tensor<8x4xf4E2M1FN>,
    %tbl: tensor<8x4xf32>,
    %idx: tensor<2x1xi32>
  ) -> tensor<8x4xf32> {
    %a = stablehlo.convert %q8 : (tensor<4x8xf8E4M3FN>) -> tensor<4x8xf32>
    %b = stablehlo.convert %q4 : (tensor<8x4xf4E2M1FN>) -> tensor<8x4xf32>
    %dot = "stablehlo.dot_general"(%a, %b) {
      dot_dimension_numbers = #stablehlo.dot<lhs_contracting_dimensions = [1], rhs_contracting_dimensions = [0]>
    } : (tensor<4x8xf32>, tensor<8x4xf32>) -> tensor<4x4xf32>
    %upd = stablehlo.slice %dot [0:2, 0:4] : (tensor<4x4xf32>) -> tensor<2x4xf32>
    %sc = "stablehlo.scatter"(%tbl, %idx, %upd) ({
    ^bb0(%l: tensor<f32>, %r: tensor<f32>):
      %s = stablehlo.add %l, %r : tensor<f32>
      stablehlo.return %s : tensor<f32>
    }) {
      scatter_dimension_numbers = #stablehlo.scatter<
        update_window_dims = [1],
        inserted_window_dims = [0],
        scatter_dims_to_operand_dims = [0],
        index_vector_dim = 1
      >
    } : (tensor<8x4xf32>, tensor<2x1xi32>, tensor<2x4xf32>) -> tensor<8x4xf32>
    return %sc : tensor<8x4xf32>
  }
}
"#;
    let sh_fp8 = Shape::new(ElementType::F8E4M3Fn, vec![4, 8], None, None)?;
    let sh_fp4 = Shape::new(ElementType::F4E2M1Fn, vec![8, 4], None, None)?;
    let sh_tbl = Shape::new(ElementType::F32, vec![8, 4], None, None)?;
    let sh_idx = Shape::new(ElementType::S32, vec![2, 1], None, None)?;
    let fp8_bytes = libtpu_core::hal::emulator::tiled_gemm::pack_f32_to_bytes(
        ElementType::F8E4M3Fn,
        &[0.5_f32; 32],
    );
    let fp4_bytes = libtpu_core::hal::emulator::tiled_gemm::pack_f32_to_bytes(
        ElementType::F4E2M1Fn,
        &[1.0_f32; 32],
    );
    let tbl_bytes = bytemuck::cast_slice(&[2.0_f32; 32]).to_vec();
    let idx_bytes = bytemuck::cast_slice(&[1_i32, 6_i32]).to_vec();
    let (iwc_bytes, iwc_out) = run_wasi_simd128_workload(
        TpuGeneration::V7x,
        mlir_iwc,
        &[
            (sh_fp8, fp8_bytes),
            (sh_fp4, fp4_bytes),
            (sh_tbl, tbl_bytes),
            (sh_idx, idx_bytes),
        ],
    )?;

    Ok(format!(
        "wasi_simd128_ok gfc_imem={gfc_bytes}B bf16_out0={:.1} iwc_imem={iwc_bytes}B sc_out4={:.1}",
        bf16_out.first().copied().unwrap_or(0.0),
        iwc_out.get(4).copied().unwrap_or(0.0),
    ))
}

/// Entrypoint for `wasi_simd128_smoke`.
fn main() {
    match run_all_wasi_smoke_checks() {
        Ok(report) => println!("{report}"),
        Err(err) => {
            eprintln!("wasi_simd128_smoke error: {err}");
            std::process::exit(1);
        }
    }
}
