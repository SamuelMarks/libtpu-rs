//! 4-Way Differential Numerical & Bitstream Parity Suite (`wgsl_differential_parity.rs`, Phase 7 §10.1).
//!
//! Verifies **`Max |Δ| <= 1.0e-06`** across:
//! 1. [`WgpuTpuHal`] in `WgslDispatchMode::FusedStructuredKernels` (structured `@compute` `WGSL` shaders),
//! 2. [`WgpuTpuHal`] in `WgslDispatchMode::RawVliwBitstreamVm` (`@workgroup_size(128, 1, 1)` in-WGSL VM),
//! 3. `PjrtCoreClient` pinned to `SimdIsaLevel::WasmSimd128` (`--xla_tpu_host_isa=wasm32_simd128`), and
//! 4. Native `PjrtCoreClient` (`VirtualVfioGasketDevice`),
//!
//! plus `1:1` binary bitstream, cycle, `32`-byte `HardwareTraceRingRecord`, and `HighwayHash64` trap parity
//! across all **6** `TensorCore` VLIW codecs (`jfc`, `dfc`, `pfc`, `vfc`, `gfc`, `iwc`) and both
//! `SparseCore` codecs (`V2` `16` B & `V3` `24` B).

#![cfg_attr(coverage_nightly, feature(coverage_attribute))]

#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod wgsl_differential_parity_suite {
    //! End-to-end 4-way differential numerical and binary VLIW bitstream parity tests.

    use std::sync::Arc;

    use libtpu_core::compiler::CompiledProgram;
    use libtpu_core::compiler::isa::{
        DragonfishIsaCodec, GenerationIsaCodec as _, GhostfishIsaCodec, IronwoodIsaCodec,
        JellyfishIsaCodec, PufferfishIsaCodec, ViperfishIsaCodec,
    };
    use libtpu_core::compiler::llo::LloBundle;
    use libtpu_core::compiler::sparsecore::{
        SparseCoreOp, SparseCoreSubcoreKind, SparseCoreV2Codec, SparseCoreV2Instruction,
        SparseCoreV3Codec, SparseCoreV3Instruction,
    };
    use libtpu_core::config::TpuInitConfig;
    use libtpu_core::hal::TpuHal as _;
    use libtpu_core::hal::wgsl::{
        check_paged_kv_wgsl_error_word, lower_compiled_program_to_wgsl_bundle,
    };
    use libtpu_core::pjrt::PjrtCoreClient;
    use libtpu_types::{
        ByteSize, ChipCoordinates, DeviceId, ElementType, LibTpuError, LibTpuResult, MemoryKind,
        Shape, TpuGeneration, WgpuAdapterFeatureMask, WgpuPowerPreferenceKind, WgslDispatchMode,
        WgslVliwTrapCode,
    };
    use libtpu_wgpu::{
        DeterministicWgslSoftwareBackend, RealWgpuBackend, WgpuRuntimePort, WgpuTpuHal,
    };

    /// Maximum permitted 4-way absolute floating-point discrepancy (`1.0e-06`).
    const MAX_PARITY_ABS_DIFF: f32 = 1.0e-6;

    /// Computes `max_i |lhs[i] - rhs[i]|` across two equal-length `f32` slices.
    ///
    /// # Arguments
    ///
    /// * `lhs` - First `f32` vector.
    /// * `rhs` - Second `f32` vector.
    fn max_abs_diff_f32(lhs: &[f32], rhs: &[f32]) -> f32 {
        assert_eq!(lhs.len(), rhs.len(), "output vector length mismatch");
        lhs.iter()
            .zip(rhs.iter())
            .fold(0.0_f32, |acc, (&a, &b)| acc.max((a - b).abs()))
    }

    /// Four-way decoded `f32` outputs `(fused_wgsl, raw_vliw_vm, wasm_simd128, native_emulator)`.
    type FourWayF32Outputs = (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>);

    /// Runs `mlir_source` across all 4 backends (`FusedStructuredKernels`, `RawVliwBitstreamVm`,
    /// `WasmSimd128`, and native `VirtualVfioGasketDevice`) and returns their decoded `f32` outputs.
    ///
    /// # Arguments
    ///
    /// * `generation` - Target Cloud TPU generation (`V2`–`V7x`).
    /// * `chip_bounds` - Virtual 3D torus mesh `[x, y, z]`.
    /// * `mlir_source` - Textual `StableHLO` / Pallas Mosaic MLIR module.
    /// * `inputs` - Slice of `(Shape, raw_le_bytes)` inputs.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if compilation or any of the 4 backend executions fails.
    fn execute_four_way_f32(
        generation: TpuGeneration,
        chip_bounds: [u32; 3],
        mlir_source: &[u8],
        inputs: &[(Shape, Vec<u8>)],
    ) -> LibTpuResult<FourWayF32Outputs> {
        let program = CompiledProgram::compile("mlir", mlir_source, &[])?;
        let out_shape =
            program
                .output_shapes
                .first()
                .cloned()
                .ok_or_else(|| LibTpuError::InvalidArgument {
                    parameter: "program",
                    reason: String::from("Program produced zero output shapes"),
                })?;
        let out_byte_len = out_shape.unpadded_byte_size().0.max(4);
        let dev0 = DeviceId(0);

        let [bx, by, bz] = chip_bounds;

        // (1) WgpuTpuHal — FusedStructuredKernels
        let run_wgpu_mode = |mode: WgslDispatchMode| -> LibTpuResult<Vec<f32>> {
            let port: Arc<dyn WgpuRuntimePort> = Arc::new(DeterministicWgslSoftwareBackend::new());
            let mut cfg = TpuInitConfig {
                generation,
                chips_per_host_bounds: ChipCoordinates::new(bx, by, bz),
                ..TpuInitConfig::default()
            };
            cfg.set_wgsl_dispatch_mode(mode);
            cfg.set_disable_dead_output_elision(true);
            let hal = WgpuTpuHal::new(&cfg, port);

            let mut in_addrs = Vec::with_capacity(inputs.len());
            for (sh, raw) in inputs {
                let alloc_sz = sh.unpadded_byte_size().0.max(raw.len()).max(4);
                let addr =
                    hal.allocate_device_memory(dev0, MemoryKind::DeviceHbm, ByteSize(alloc_sz))?;
                if !raw.is_empty() {
                    hal.write_device_memory(dev0, addr, raw)?;
                }
                in_addrs.push(addr);
            }
            let out_addr =
                hal.allocate_device_memory(dev0, MemoryKind::DeviceHbm, ByteSize(out_byte_len))?;
            hal.execute_program(dev0, &program, &in_addrs, &[out_addr])?;
            let mut out_raw = vec![0_u8; out_shape.unpadded_byte_size().0];
            if !out_raw.is_empty() {
                hal.read_device_memory(dev0, out_addr, &mut out_raw)?;
            }
            Ok(libtpu_core::hal::emulator::tiled_gemm::unpack_bytes_to_f32(
                out_shape.element_type,
                &out_raw,
            ))
        };

        let out_fused = run_wgpu_mode(WgslDispatchMode::FusedStructuredKernels)?;
        let out_vliw_vm = run_wgpu_mode(WgslDispatchMode::RawVliwBitstreamVm)?;

        // (3) SimdIsaLevel::WasmSimd128 & (4) Native VirtualVfioGasketDevice
        let run_pjrt_client = |extra_flags: &str| -> LibTpuResult<Vec<f32>> {
            let mut cfg = TpuInitConfig::default();
            let gen_name = match generation {
                TpuGeneration::V2 => "v2",
                TpuGeneration::V3 => "v3",
                TpuGeneration::V4 => "v4",
                TpuGeneration::V4Lite => "v4lite",
                TpuGeneration::V5e => "v5e",
                TpuGeneration::V5p => "v5p",
                TpuGeneration::V6e => "v6e",
                TpuGeneration::V7x => "v7x",
            };
            let init_str = format!(
                "--tpu_driver_mode=simulated --tpu_generation={gen_name} \
             --tpu_chips_per_host_bounds={bx},{by},{bz} \
             --xla_tpu_disable_dead_output_elision=true {extra_flags}"
            );
            cfg.apply_init_args(init_str.trim())?;
            let client = PjrtCoreClient::from_config(&cfg);
            let loaded = client.compile_and_load("mlir", mlir_source, &[])?;
            let mut bufs = Vec::with_capacity(inputs.len());
            for (sh, raw) in inputs {
                bufs.push(client.buffer_from_host(dev0, sh.clone(), raw)?);
            }
            let buf_refs: Vec<&_> = bufs.iter().collect();
            let mem_id = bufs
                .first()
                .map_or(libtpu_types::MemorySpaceId(0), |b| b.memory_id);
            let outs = loaded.execute_on_device(dev0, mem_id, &buf_refs)?;
            let out_raw = outs
                .first()
                .map(libtpu_core::pjrt::PjrtCoreBuffer::to_host_bytes)
                .transpose()?
                .unwrap_or_default();
            Ok(libtpu_core::hal::emulator::tiled_gemm::unpack_bytes_to_f32(
                out_shape.element_type,
                &out_raw,
            ))
        };

        let out_wasm_simd128 = run_pjrt_client("--xla_tpu_host_isa=wasm32_simd128")?;
        let out_native = run_pjrt_client("")?;
        Ok((out_fused, out_vliw_vm, out_wasm_simd128, out_native))
    }

    /// Asserts pairwise `Max |Δ| <= 1.0e-06` across all 4 execution backends.
    ///
    /// # Arguments
    ///
    /// * `workload_label` - Diagnostic workload identifier.
    /// * `outputs` - `(fused_wgsl, raw_vliw_vm, wasm_simd128, native_emulator)` output tuple.
    fn assert_four_way_parity(workload_label: &str, outputs: &FourWayF32Outputs) {
        let (fused, vliw, wasm128, native) = outputs;
        assert!(!native.is_empty(), "{workload_label}: empty output");
        let d_fused = max_abs_diff_f32(fused, native);
        let d_vliw = max_abs_diff_f32(vliw, native);
        let d_wasm = max_abs_diff_f32(wasm128, native);
        assert!(
            d_fused <= MAX_PARITY_ABS_DIFF,
            "{workload_label}: Fused WGSL vs Native Max |Δ| = {d_fused:e} > {MAX_PARITY_ABS_DIFF:e}"
        );
        assert!(
            d_vliw <= MAX_PARITY_ABS_DIFF,
            "{workload_label}: Raw VLIW WGSL VM vs Native Max |Δ| = {d_vliw:e} > {MAX_PARITY_ABS_DIFF:e}"
        );
        assert!(
            d_wasm <= MAX_PARITY_ABS_DIFF,
            "{workload_label}: WasmSimd128 vs Native Max |Δ| = {d_wasm:e} > {MAX_PARITY_ABS_DIFF:e}"
        );
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn verifies_all_6_vliw_codecs_and_sparsecore_v2_v3_bitstream_and_trap_parity() {
        let port: Arc<dyn WgpuRuntimePort> = Arc::new(DeterministicWgslSoftwareBackend::new());
        let mut cfg = TpuInitConfig::default();
        cfg.set_wgsl_dispatch_mode(WgslDispatchMode::RawVliwBitstreamVm);
        let hal = WgpuTpuHal::new(&cfg, port);

        let mut b0 = LloBundle {
            stall_cycles: 1,
            ..LloBundle::default()
        };
        b0.vector_slots[0].opcode = 1;
        b0.dma_slot.sync_flag_id = 3;

        let mut b1 = LloBundle::default();
        b1.matrix_slots[0].opcode = 1;
        b1.dma_slot.sync_flag_id = 5;

        let sc_v2_bytes = SparseCoreV2Codec::encode(&SparseCoreV2Instruction {
            subcore: SparseCoreSubcoreKind::Tec,
            op: SparseCoreOp::OptimizerUpdate,
            optimizer_id: 1,
            spmem_offset: 0,
            hbm_page_offset: 0,
            transfer_bytes: 64,
            sync_flag_id: 9,
        });
        let sc_v3_bytes = SparseCoreV3Codec::encode(&SparseCoreV3Instruction {
            subcore: SparseCoreSubcoreKind::Tac,
            op: SparseCoreOp::VectorCombinerReduce,
            optimizer_id: 7,
            quant_mode: 1,
            vector_lanes: 16,
            spmem_offset: 0,
            hbm3e_byte_address: 0,
            sync_flag_id: 11,
        });

        let cases: [(TpuGeneration, Vec<u8>, Vec<u8>, usize); 6] = [
            (
                TpuGeneration::V2,
                [
                    JellyfishIsaCodec::encode_bundle(&b0).as_slice(),
                    JellyfishIsaCodec::encode_bundle(&b1).as_slice(),
                ]
                .concat(),
                Vec::new(),
                32,
            ),
            (
                TpuGeneration::V3,
                [
                    DragonfishIsaCodec::encode_bundle(&b0).as_slice(),
                    DragonfishIsaCodec::encode_bundle(&b1).as_slice(),
                ]
                .concat(),
                Vec::new(),
                32,
            ),
            (
                TpuGeneration::V4,
                [
                    PufferfishIsaCodec::encode_bundle(&b0).as_slice(),
                    PufferfishIsaCodec::encode_bundle(&b1).as_slice(),
                ]
                .concat(),
                sc_v2_bytes.to_vec(),
                40,
            ),
            (
                TpuGeneration::V5e,
                [
                    ViperfishIsaCodec::encode_bundle(&b0).as_slice(),
                    ViperfishIsaCodec::encode_bundle(&b1).as_slice(),
                ]
                .concat(),
                sc_v2_bytes.to_vec(),
                52,
            ),
            (
                TpuGeneration::V6e,
                [
                    GhostfishIsaCodec::encode_bundle(&b0).as_slice(),
                    GhostfishIsaCodec::encode_bundle(&b1).as_slice(),
                ]
                .concat(),
                sc_v3_bytes.to_vec(),
                64,
            ),
            (
                TpuGeneration::V7x,
                [
                    IronwoodIsaCodec::encode_bundle(&b0).as_slice(),
                    IronwoodIsaCodec::encode_bundle(&b1).as_slice(),
                ]
                .concat(),
                sc_v3_bytes.to_vec(),
                64,
            ),
        ];

        for (tpu_gen, raw_imem, raw_sc, bundle_width) in &cases {
            assert_eq!(raw_imem.len(), bundle_width * 2);
            let expected_sc_retired = u32::from(!raw_sc.is_empty());
            let res = hal.execute_raw_vliw_imem_blocking(
                *tpu_gen,
                raw_imem,
                raw_sc,
                &[vec![0_u8; 16]],
                &[16],
                true,
            );
            assert!(res.is_ok(), "Raw VLIW VM failed for {tpu_gen:?}");
            if let Ok((outs, summary, traces)) = res {
                assert_eq!(outs.len(), 1);
                assert_eq!(summary.tc_bundles_retired, 2);
                assert_eq!(summary.sc_instructions_retired, expected_sc_retired);
                assert_eq!(summary.final_pc_bytes, (bundle_width * 2) as u64);
                assert_eq!(summary.trap_code, WgslVliwTrapCode::None as u32);
                // Bundle 0: VPU (2) + stall (1) = 3 cycles; Bundle 1: MXU (8) = 8 cycles; SC: +4 cycles
                let expected_cycles = 11 + u64::from(expected_sc_retired) * 4;
                assert_eq!(summary.cycles_elapsed, expected_cycles);
                assert_eq!(
                    traces.len(),
                    2 + usize::try_from(expected_sc_retired).unwrap_or(0)
                );
                if let Some(first_trace) = traces.first() {
                    assert_eq!(first_trace.unit_tag, 1);
                    assert_eq!(first_trace.to_le_bytes().len(), 32);
                }
            }

            // 1. Misaligned IMEM length trap
            let misaligned = raw_imem
                .get(..bundle_width.saturating_sub(3))
                .unwrap_or(&[]);
            let mis_res =
                hal.execute_raw_vliw_imem_blocking(*tpu_gen, misaligned, &[], &[], &[16], false);
            assert!(matches!(
                mis_res,
                Err(LibTpuError::WgslVliwBitstreamTrap(_))
            ));

            // 2. Corrupt magic byte trap
            let mut bad_magic = raw_imem.clone();
            if let Some(m) = bad_magic.first_mut() {
                *m ^= 0xFF;
            }
            let magic_res =
                hal.execute_raw_vliw_imem_blocking(*tpu_gen, &bad_magic, &[], &[], &[16], false);
            assert!(matches!(
                magic_res,
                Err(LibTpuError::WgslVliwBitstreamTrap(_))
            ));

            // 3. Corrupt HighwayHash64 tag byte 7 trap
            let mut bad_tag = raw_imem.clone();
            if let Some(t) = bad_tag.get_mut(7) {
                *t ^= 0xAA;
            }
            let tag_res =
                hal.execute_raw_vliw_imem_blocking(*tpu_gen, &bad_tag, &[], &[], &[16], false);
            assert!(matches!(
                tag_res,
                Err(LibTpuError::WgslVliwBitstreamTrap(_))
            ));

            // 4. Corrupt SparseCore HighwayHash64 tag byte 3 trap when SC is present
            if !raw_sc.is_empty() {
                let mut bad_sc = raw_sc.clone();
                if let Some(st) = bad_sc.get_mut(3) {
                    *st ^= 0x3C;
                }
                let sc_trap = hal.execute_raw_vliw_imem_blocking(
                    *tpu_gen,
                    raw_imem,
                    &bad_sc,
                    &[],
                    &[16],
                    false,
                );
                assert!(matches!(
                    sc_trap,
                    Err(LibTpuError::WgslVliwBitstreamTrap(_))
                ));
            }
        }

        // 5. Pass-segmented VLIW VM -> ICI Collective DMA -> VLIW VM stream
        let mut b_ici = LloBundle::default();
        b_ici.dma_slot.dma_opcode = 14;
        b_ici.dma_slot.collective_op = 14;
        let segmented_stream = [
            GhostfishIsaCodec::encode_bundle(&b0).as_slice(),
            GhostfishIsaCodec::encode_bundle(&b_ici).as_slice(),
            GhostfishIsaCodec::encode_bundle(&b1).as_slice(),
        ]
        .concat();
        let seg_res = hal.execute_raw_vliw_imem_blocking(
            TpuGeneration::V6e,
            &segmented_stream,
            &[],
            &[vec![0_u8; 64]],
            &[64],
            true,
        );
        assert!(seg_res.is_ok_and(|(_, sum, _)| sum.tc_bundles_retired == 3));
    }

    #[test]
    fn verifies_4way_dot_general_f32_bf16_fp8_mxfp4_skinny_m_and_convolution_parity() {
        // 1. Dense F32 DotGeneral (16x16x16)
        let f32_vals_a: Vec<f32> = (0_u16..256)
            .map(|i| (f32::from(i % 13) - 6.0) * 0.125)
            .collect();
        let f32_vals_b: Vec<f32> = (0_u16..256)
            .map(|i| (f32::from(i % 11) - 5.0) * 0.25)
            .collect();
        let sh_16x16_f32 = Shape::new(ElementType::F32, vec![16, 16], None, None);
        assert!(sh_16x16_f32.is_ok());
        if let Ok(sh) = sh_16x16_f32 {
            let mlir_f32 = br#"
module @dot_f32 {
  func.func @main(%a: tensor<16x16xf32>, %b: tensor<16x16xf32>) -> tensor<16x16xf32> {
    %0 = "stablehlo.dot_general"(%a, %b) {
      dot_dimension_numbers = #stablehlo.dot<lhs_contracting_dimensions = [1], rhs_contracting_dimensions = [0]>
    } : (tensor<16x16xf32>, tensor<16x16xf32>) -> tensor<16x16xf32>
    return %0 : tensor<16x16xf32>
  }
}
"#;
            let outs = execute_four_way_f32(
                TpuGeneration::V6e,
                [1, 1, 1],
                mlir_f32,
                &[
                    (sh.clone(), bytemuck::cast_slice(&f32_vals_a).to_vec()),
                    (sh, bytemuck::cast_slice(&f32_vals_b).to_vec()),
                ],
            );
            assert!(outs.is_ok());
            if let Ok(o) = outs {
                assert_four_way_parity("dot_general_16x16_f32", &o);
            }
        }

        // 2. BF16 DotGeneral & Skinny-M (M = 4, K = 32, N = 16)
        let sh_m4_k32_bf16 = Shape::new(ElementType::Bf16, vec![4, 32], None, None);
        let sh_k32_n16_bf16 = Shape::new(ElementType::Bf16, vec![32, 16], None, None);
        if let (Ok(sh_a), Ok(sh_b)) = (sh_m4_k32_bf16, sh_k32_n16_bf16) {
            let a_bf16 = libtpu_core::hal::emulator::tiled_gemm::pack_f32_to_bytes(
                ElementType::Bf16,
                f32_vals_a.get(..128).unwrap_or(&f32_vals_a),
            );
            let b_bf16 = libtpu_core::hal::emulator::tiled_gemm::pack_f32_to_bytes(
                ElementType::Bf16,
                &(0_u16..512)
                    .map(|i| (f32::from(i % 7) - 3.0) * 0.5)
                    .collect::<Vec<_>>(),
            );
            let mlir_skinny_bf16 = br#"
module @dot_skinny_bf16 {
  func.func @main(%a: tensor<4x32xbf16>, %b: tensor<32x16xbf16>) -> tensor<4x16xf32> {
    %0 = "stablehlo.dot_general"(%a, %b) {
      dot_dimension_numbers = #stablehlo.dot<lhs_contracting_dimensions = [1], rhs_contracting_dimensions = [0]>
    } : (tensor<4x32xbf16>, tensor<32x16xbf16>) -> tensor<4x16xf32>
    return %0 : tensor<4x16xf32>
  }
}
"#;
            let outs = execute_four_way_f32(
                TpuGeneration::V6e,
                [1, 1, 1],
                mlir_skinny_bf16,
                &[(sh_a, a_bf16), (sh_b, b_bf16)],
            );
            assert!(outs.is_ok());
            if let Ok(o) = outs {
                assert_four_way_parity("dot_skinny_m4_32x16_bf16", &o);
            }
        }

        // 3. FP8 (F8E4M3FN & F8E5M2) cast-fed DotGeneral + Ironwood MXFP4 (F4E2M1FN) convert-dot
        for (dtype, mlir_ty, label) in [
            (ElementType::F8E4M3Fn, "f8E4M3FN", "dot_fp8_e4m3fn"),
            (ElementType::F8E5M2, "f8E5M2", "dot_fp8_e5m2"),
            (ElementType::F4E2M1Fn, "f4E2M1FN", "dot_ironwood_mxfp4"),
        ] {
            let sh_q = Shape::new(dtype, vec![8, 32], None, None);
            let sh_rhs = Shape::new(ElementType::F32, vec![32, 8], None, None);
            if let (Ok(sq), Ok(sr)) = (sh_q, sh_rhs) {
                let q_bytes =
                    libtpu_core::hal::emulator::tiled_gemm::pack_f32_to_bytes(dtype, &f32_vals_a);
                let r_bytes = bytemuck::cast_slice(&f32_vals_b).to_vec();
                let mlir = format!(
                    r#"
module @{label} {{
  func.func @main(%q: tensor<8x32x{mlir_ty}>, %w: tensor<32x8xf32>) -> tensor<8x8xf32> {{
    %qf = stablehlo.convert %q : (tensor<8x32x{mlir_ty}>) -> tensor<8x32xf32>
    %0 = "stablehlo.dot_general"(%qf, %w) {{
      dot_dimension_numbers = #stablehlo.dot<lhs_contracting_dimensions = [1], rhs_contracting_dimensions = [0]>
    }} : (tensor<8x32xf32>, tensor<32x8xf32>) -> tensor<8x8xf32>
    return %0 : tensor<8x8xf32>
  }}
}}
"#
                );
                let outs = execute_four_way_f32(
                    TpuGeneration::V7x,
                    [1, 1, 1],
                    mlir.as_bytes(),
                    &[(sq, q_bytes), (sr, r_bytes)],
                );
                assert!(outs.is_ok(), "{label} failed: {:?}", outs.err());
                if let Ok(o) = outs {
                    assert_four_way_parity(label, &o);
                }
            }
        }

        // 4. 2D Spatial Convolution
        let sh_img = Shape::new(ElementType::F32, vec![1, 4, 4, 2], None, None);
        let sh_ker = Shape::new(ElementType::F32, vec![2, 2, 2, 2], None, None);
        if let (Ok(si), Ok(sk)) = (sh_img, sh_ker) {
            let img: Vec<f32> = (0_u16..32).map(|i| f32::from(i) * 0.25).collect();
            let ker: Vec<f32> = (0_u16..16)
                .map(|i| (f32::from(i % 5) - 2.0) * 0.5)
                .collect();
            let mlir_conv = br"
module @conv2d_4way {
  func.func @main(%x: tensor<1x4x4x2xf32>, %k: tensor<2x2x2x2xf32>) -> tensor<1x3x3x2xf32> {
    %0 = stablehlo.convolution(%x, %k)
      dim_numbers = [b, 0, 1, f]x[0, 1, i, o]->[b, 0, 1, f],
      window = {stride = [1, 1], pad = [[0, 0], [0, 0]]}
      {batch_group_count = 1 : i64, feature_group_count = 1 : i64}
      : (tensor<1x4x4x2xf32>, tensor<2x2x2x2xf32>) -> tensor<1x3x3x2xf32>
    return %0 : tensor<1x3x3x2xf32>
  }
}
";
            let outs = execute_four_way_f32(
                TpuGeneration::V6e,
                [1, 1, 1],
                mlir_conv,
                &[
                    (si, bytemuck::cast_slice(&img).to_vec()),
                    (sk, bytemuck::cast_slice(&ker).to_vec()),
                ],
            );
            assert!(outs.is_ok());
            if let Ok(o) = outs {
                assert_four_way_parity("conv2d_nhwc_f32", &o);
            }
        }
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn verifies_4way_eup_dag_threefry_attention_paged_kv_sparsecore_and_ici_parity() {
        // 1. FusedElementwiseDag + Calibrated VPU EUP Transcendentals (exp, tanh, rsqrt)
        let sh_16 = Shape::new(ElementType::F32, vec![16], None, None);
        if let Ok(s16) = sh_16 {
            let xs: Vec<f32> = (0_u16..16)
                .map(|i| f32::from(i).mul_add(0.1, 0.25))
                .collect();
            let ys: Vec<f32> = (0_u16..16)
                .map(|i| f32::from(i).mul_add(0.05, 1.0))
                .collect();
            let mlir_eup = br"
module @fused_eup_dag {
  func.func @main(%x: tensor<16xf32>, %y: tensor<16xf32>) -> tensor<16xf32> {
    %0 = stablehlo.add %x, %y : tensor<16xf32>
    %1 = stablehlo.tanh %0 : tensor<16xf32>
    %2 = stablehlo.exponential %1 : tensor<16xf32>
    %3 = stablehlo.rsqrt %2 : tensor<16xf32>
    return %3 : tensor<16xf32>
  }
}
";
            let outs = execute_four_way_f32(
                TpuGeneration::V6e,
                [1, 1, 1],
                mlir_eup,
                &[
                    (s16.clone(), bytemuck::cast_slice(&xs).to_vec()),
                    (s16, bytemuck::cast_slice(&ys).to_vec()),
                ],
            );
            assert!(outs.is_ok());
            if let Ok(o) = outs {
                assert_four_way_parity("fused_eup_dag_f32", &o);
            }
        }

        // 2. ThreeFry2x32 PRNG + Bitwise projection
        let sh_key = Shape::new(ElementType::U64, vec![2], None, None);
        if let Ok(sk) = sh_key {
            let key_bytes: Vec<u8> = [0x1234_5678_9ABC_DEF0_u64, 0x0FED_CBA9_8765_4321_u64]
                .into_iter()
                .flat_map(u64::to_le_bytes)
                .collect();
            let mlir_rng = br"
module @threefry_4way {
  func.func @main(%k: tensor<2xui64>) -> tensor<16xui32> {
    %st, %bits = stablehlo.rng_bit_generator %k, algorithm = THREE_FRY : (tensor<2xui64>) -> (tensor<2xui64>, tensor<16xui32>)
    return %bits : tensor<16xui32>
  }
}
";
            let outs =
                execute_four_way_f32(TpuGeneration::V6e, [1, 1, 1], mlir_rng, &[(sk, key_bytes)]);
            assert!(outs.is_ok());
            if let Ok(o) = outs {
                assert_four_way_parity("threefry2x32_u32", &o);
            }
        }

        // 3. Online-Softmax Scaled Dot-Product FlashAttention pattern
        let sh_qkv = Shape::new(ElementType::F32, vec![1, 2, 8, 8], None, None);
        if let Ok(sq) = sh_qkv {
            let q: Vec<f32> = (0_u16..128)
                .map(|i| (f32::from(i % 9) - 4.0) * 0.1)
                .collect();
            let k: Vec<f32> = (0_u16..128)
                .map(|i| (f32::from(i % 7) - 3.0) * 0.1)
                .collect();
            let v: Vec<f32> = (0_u16..128)
                .map(|i| (f32::from(i % 5) - 2.0) * 0.2)
                .collect();
            let mlir_attn = br#"
module @flash_attn_4way {
  func.func @main(%q: tensor<1x2x8x8xf32>, %k: tensor<1x2x8x8xf32>, %v: tensor<1x2x8x8xf32>) -> tensor<1x2x8x8xf32> {
    %scores = "stablehlo.dot_general"(%q, %k) {
      dot_dimension_numbers = #stablehlo.dot<
        lhs_batching_dimensions = [0, 1],
        rhs_batching_dimensions = [0, 1],
        lhs_contracting_dimensions = [3],
        rhs_contracting_dimensions = [3]
      >
    } : (tensor<1x2x8x8xf32>, tensor<1x2x8x8xf32>) -> tensor<1x2x8x8xf32>
    %exp = stablehlo.exponential %scores : tensor<1x2x8x8xf32>
    %out = "stablehlo.dot_general"(%exp, %v) {
      dot_dimension_numbers = #stablehlo.dot<
        lhs_batching_dimensions = [0, 1],
        rhs_batching_dimensions = [0, 1],
        lhs_contracting_dimensions = [3],
        rhs_contracting_dimensions = [2]
      >
    } : (tensor<1x2x8x8xf32>, tensor<1x2x8x8xf32>) -> tensor<1x2x8x8xf32>
    return %out : tensor<1x2x8x8xf32>
  }
}
"#;
            let outs = execute_four_way_f32(
                TpuGeneration::V6e,
                [1, 1, 1],
                mlir_attn,
                &[
                    (sq.clone(), bytemuck::cast_slice(&q).to_vec()),
                    (sq.clone(), bytemuck::cast_slice(&k).to_vec()),
                    (sq, bytemuck::cast_slice(&v).to_vec()),
                ],
            );
            assert!(outs.is_ok());
            if let Ok(o) = outs {
                assert_four_way_parity("flash_attention_pattern_f32", &o);
            }
        }

        // 4. Pallas Ragged Paged KV-Cache Bounds Trap Mapping (`PagedKvCacheBlockTableError`)
        assert!(check_paged_kv_wgsl_error_word(&[0, 0, 0, 0], 16, 64).is_ok());
        let oob_trap = check_paged_kv_wgsl_error_word(&[1, 2, 99, 16], 16, 64);
        assert!(matches!(
            oob_trap,
            Err(LibTpuError::PagedKvCacheBlockTableError(_))
        ));

        // 5. SparseCore Scatter Update & 2x2x1 Virtual Torus AllReduce / AllGather / ReduceScatter
        let sh_tbl = Shape::new(ElementType::F32, vec![8, 4], None, None);
        let sh_idx = Shape::new(ElementType::S32, vec![2, 1], None, None);
        let sh_upd = Shape::new(ElementType::F32, vec![2, 4], None, None);
        if let (Ok(st), Ok(si), Ok(su)) = (sh_tbl, sh_idx, sh_upd) {
            let tbl: Vec<f32> = vec![1.0; 32];
            let idx: [i32; 2] = [1, 5];
            let upd: Vec<f32> = vec![0.5; 8];
            let mlir_scatter = br#"
module @sparse_scatter_4way {
  func.func @main(%tbl: tensor<8x4xf32>, %idx: tensor<2x1xi32>, %upd: tensor<2x4xf32>) -> tensor<8x4xf32> {
    %0 = "stablehlo.scatter"(%tbl, %idx, %upd) ({
    ^bb0(%lhs: tensor<f32>, %rhs: tensor<f32>):
      %sum = stablehlo.add %lhs, %rhs : tensor<f32>
      stablehlo.return %sum : tensor<f32>
    }) {
      scatter_dimension_numbers = #stablehlo.scatter<
        update_window_dims = [1],
        inserted_window_dims = [0],
        scatter_dims_to_operand_dims = [0],
        index_vector_dim = 1
      >
    } : (tensor<8x4xf32>, tensor<2x1xi32>, tensor<2x4xf32>) -> tensor<8x4xf32>
    return %0 : tensor<8x4xf32>
  }
}
"#;
            let outs = execute_four_way_f32(
                TpuGeneration::V7x,
                [1, 1, 1],
                mlir_scatter,
                &[
                    (st, bytemuck::cast_slice(&tbl).to_vec()),
                    (si, bytemuck::cast_slice(&idx).to_vec()),
                    (su, bytemuck::cast_slice(&upd).to_vec()),
                ],
            );
            assert!(outs.is_ok());
            if let Ok(o) = outs {
                assert_four_way_parity("sparsecore_scatter_add_f32", &o);
            }
        }

        let sh_vec8 = Shape::new(ElementType::F32, vec![8], None, None);
        if let Ok(sv8) = sh_vec8 {
            let v8: [f32; 8] = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
            let mlir_ar = br#"
module @ici_all_reduce_2x2x1 {
  func.func @main(%x: tensor<8xf32>) -> tensor<8xf32> {
    %0 = "stablehlo.all_reduce"(%x) ({
    ^bb0(%a: tensor<f32>, %b: tensor<f32>):
      %s = stablehlo.add %a, %b : tensor<f32>
      stablehlo.return %s : tensor<f32>
    }) {replica_groups = dense<[[0]]>} : (tensor<8xf32>) -> tensor<8xf32>
    return %0 : tensor<8xf32>
  }
}
"#;
            let outs = execute_four_way_f32(
                TpuGeneration::V6e,
                [2, 2, 1],
                mlir_ar,
                &[(sv8, bytemuck::cast_slice(&v8).to_vec())],
            );
            assert!(outs.is_ok());
            if let Ok(o) = outs {
                assert_four_way_parity("ici_2x2x1_all_reduce_f32", &o);
            }
        }
    }

    #[test]
    fn verifies_shader_f16_lowering_and_physical_wgpu_metal_vulkan_when_present() {
        let mlir = br"
module @real_gpu_smoke {
  func.func @main(%a: tensor<4xf32>, %b: tensor<4xf32>) -> tensor<4xf32> {
    %0 = stablehlo.add %a, %b : tensor<4xf32>
    return %0 : tensor<4xf32>
  }
}
";
        let prog_res = CompiledProgram::compile("mlir", mlir, &[]);
        assert!(prog_res.is_ok());
        let Ok(prog) = prog_res else {
            return;
        };

        // Verify SHADER_F16 specialization emits `enable f16;` stages cleanly
        let f16_bundle = lower_compiled_program_to_wgsl_bundle(
            &prog,
            TpuGeneration::V6e,
            WgslDispatchMode::FusedStructuredKernels,
            WgpuAdapterFeatureMask::SHADER_F16 | WgpuAdapterFeatureMask::TIMESTAMP_QUERY,
            1,
            true,
        );
        assert!(f16_bundle.is_ok_and(|b| {
            !b.stages.is_empty()
                && b.stages
                    .iter()
                    .all(|s| s.uses_shader_f16 && s.wgsl_source.contains("enable f16;"))
        }));

        // Opportunistically exercise RealWgpuBackend on Apple Metal / Linux Vulkan / Windows DX12 when a GPU is available
        if let Ok(real_backend) = RealWgpuBackend::new_blocking(WgpuPowerPreferenceKind::LowPower) {
            let port: Arc<dyn WgpuRuntimePort> = Arc::new(real_backend);
            let telem = port.adapter_telemetry(0, "fused_kernels");
            assert_ne!(telem.adapter_name, "");
            if let Ok(buf) = port.create_storage_buffer(16, "smoke_buf") {
                let payload: [f32; 4] = [3.5, -1.25, 7.0, 9.5];
                assert!(
                    port.write_buffer(buf, 0, bytemuck::cast_slice(&payload))
                        .is_ok()
                );
                if let Ok(readback) = port.read_buffer_blocking(buf, 0, 16) {
                    assert_eq!(bytemuck::cast_slice::<u8, f32>(&readback), &payload);
                }
                assert!(port.destroy_storage_buffer(buf).is_ok());
            }
        }
    }
}
