//! `SimdIsaLevel` probing, cache blocking, and tiled N-D convolution group/dilation tests.
#![allow(clippy::too_many_lines)]

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

use crate::types::MemoryLayout;

/// Deterministic mock [`crate::hal::AmxTileLifecyclePort`] testing `Ok`, `EPERM` fallback, and forced error.
#[derive(Debug)]
struct MockAmxPort {
    /// Whether CPUID supports `AMX-BF16`.
    cpu_ok: bool,
    /// Whether OS `ARCH_REQ_XCOMP_PERM` grants `XTILEDATA`.
    grant_ok: bool,
}

impl AmxTileLifecyclePort for MockAmxPort {
    fn cpu_supports_amx_bf16(&self) -> bool {
        self.cpu_ok
    }
    fn request_xtiledata_permission(
        &self,
    ) -> LibTpuResult<crate::types::XfeatureTilePermissionFlags> {
        if self.cpu_ok && self.grant_ok {
            Ok(crate::types::XfeatureTilePermissionFlags::AMX_FULL)
        } else {
            Err(LibTpuError::amx_tile_configuration_error(
                0,
                1,
                0,
                16,
                64,
                Some(1),
                String::from("EPERM"),
            ))
        }
    }
}

#[test]
fn test_amx_host_isa_resolution_and_override() {
    assert_eq!(SimdIsaLevel::parse_flag_name("unknown_isa"), None);
    assert_eq!(
        SimdIsaLevel::resolve_for_matrix_capabilities(
            "x86_64",
            HostSimdFeatureMask::BASE_SIMD | HostSimdFeatureMask::AVX512_FMA,
        ),
        SimdIsaLevel::X86Avx512Fma
    );
    assert_eq!(
        SimdIsaLevel::resolve_for_matrix_capabilities("x86_64", HostSimdFeatureMask::all()),
        SimdIsaLevel::X86AmxBf16
    );
    assert!(SimdIsaLevel::X86AmxBf16.uses_fused_bf16_pair_gemm());
    assert!(SimdIsaLevel::X86Avx512Fma.uses_fused_bf16_pair_gemm());
    assert!(SimdIsaLevel::Aarch64NeonBf16.uses_fused_bf16_pair_gemm());
    assert!(!SimdIsaLevel::ScalarPortable.uses_fused_bf16_pair_gemm());
    assert!(!SimdIsaLevel::Aarch64Neon.uses_fused_bf16_pair_gemm());

    let granted = MockAmxPort {
        cpu_ok: true,
        grant_ok: true,
    };
    let denied = MockAmxPort {
        cpu_ok: true,
        grant_ok: false,
    };
    let no_cpu = MockAmxPort {
        cpu_ok: false,
        grant_ok: false,
    };
    assert_eq!(
        SimdIsaLevel::resolve_configured_host_isa(None, &granted, SimdIsaLevel::X86Avx512Bf16),
        Ok(SimdIsaLevel::X86AmxBf16)
    );
    assert_eq!(
        SimdIsaLevel::resolve_configured_host_isa(
            Some("auto"),
            &denied,
            SimdIsaLevel::X86Avx512Bf16
        ),
        Ok(SimdIsaLevel::X86Avx512Bf16)
    );
    assert_eq!(
        SimdIsaLevel::resolve_configured_host_isa(Some(""), &no_cpu, SimdIsaLevel::X86Avx512Fma),
        Ok(SimdIsaLevel::X86Avx512Fma)
    );
    assert_eq!(
        SimdIsaLevel::resolve_configured_host_isa(
            Some("x86_amx_bf16"),
            &granted,
            SimdIsaLevel::X86Avx512Bf16
        ),
        Ok(SimdIsaLevel::X86AmxBf16)
    );
    assert!(matches!(
        SimdIsaLevel::resolve_configured_host_isa(
            Some("x86_amx_bf16"),
            &denied,
            SimdIsaLevel::X86Avx512Bf16
        ),
        Err(LibTpuError::AmxTileConfigurationError(_))
    ));
    assert_eq!(
        SimdIsaLevel::resolve_configured_host_isa(
            Some("x86_avx512_fma"),
            &denied,
            SimdIsaLevel::ScalarPortable
        ),
        Ok(SimdIsaLevel::X86Avx512Fma)
    );
    assert!(
        SimdIsaLevel::resolve_configured_host_isa(
            Some("bogus_isa"),
            &denied,
            SimdIsaLevel::ScalarPortable
        )
        .is_err()
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn test_simd_isa_level_numa_workers_and_override_parity() {
    assert_eq!(SimdIsaLevel::default(), SimdIsaLevel::ScalarPortable);
    for raw in 0_u8..=9 {
        let isa = SimdIsaLevel::from_raw(raw);
        assert!(isa.as_raw() <= 8);
        let (mr, nr) = isa.microkernel_tile_mr_nr();
        assert!(mr >= 4 && nr >= 8);
        assert_ne!(isa.to_string(), "");
        assert_ne!(format!("{isa:?}"), "");
        assert_eq!(SimdIsaLevel::parse_flag_name(&isa.to_string()), Some(isa));
    }
    assert_eq!(
        SimdIsaLevel::resolve_for_capabilities("aarch64", true, true),
        SimdIsaLevel::Aarch64NeonBf16
    );
    assert_eq!(
        SimdIsaLevel::resolve_for_capabilities("aarch64", true, false),
        SimdIsaLevel::Aarch64Neon
    );
    assert_eq!(
        SimdIsaLevel::resolve_for_capabilities("aarch64", false, false),
        SimdIsaLevel::ScalarPortable
    );
    assert_eq!(
        SimdIsaLevel::resolve_for_capabilities("x86_64", true, true),
        SimdIsaLevel::X86Avx512Bf16
    );
    assert_eq!(
        SimdIsaLevel::resolve_for_extended_capabilities("x86_64", true, true, true),
        SimdIsaLevel::X86Avx512Fp16Fp8
    );
    assert_eq!(
        SimdIsaLevel::resolve_for_capabilities("x86_64", true, false),
        SimdIsaLevel::X86Avx2Fma
    );
    assert_eq!(
        SimdIsaLevel::resolve_for_capabilities("x86_64", false, false),
        SimdIsaLevel::ScalarPortable
    );
    assert_eq!(
        SimdIsaLevel::resolve_for_capabilities("riscv64", true, true),
        SimdIsaLevel::ScalarPortable
    );

    assert_eq!(
        resolve_numa_gemm_worker_count(Some("0-55,112-167"), None, 224),
        Ok(WorkerThreadCount(56))
    );
    for sub_idx in 0..8 {
        assert!(spmd_subteam_gemm_worker_pool(sub_idx).worker_count() >= 1);
    }
    assert_eq!(
        resolve_numa_gemm_worker_count(None, None, 12),
        Ok(WorkerThreadCount(12))
    );
    assert_eq!(
        resolve_numa_gemm_worker_count(Some("0-15"), Some("24"), 16),
        Ok(WorkerThreadCount(24))
    );
    assert!(resolve_numa_gemm_worker_count(None, Some("0"), 8).is_err());
    assert!(resolve_numa_gemm_worker_count(None, Some("bad"), 8).is_err());

    let host_isa = SimdIsaLevel::detect_host();
    assert_eq!(SimdIsaLevel::detect_with_override(None), host_isa);
    assert_eq!(SimdIsaLevel::parse_host_isa_from_init_args(None), None);
    assert_eq!(
        SimdIsaLevel::parse_host_isa_from_init_args(Some("--tpu_generation=v6e")),
        None
    );
    assert_eq!(
        SimdIsaLevel::parse_host_isa_from_init_args(Some("--my_xla_tpu_host_isa_other=1")),
        None
    );
    assert_eq!(
        SimdIsaLevel::parse_host_isa_from_init_args(Some("--xla_tpu_host_isa=scalar_portable")),
        Some(SimdIsaLevel::ScalarPortable)
    );
    let _ = SimdIsaLevel::explicit_configured_override();

    let lhs: Vec<f32> = (0_u16..(2 * 13 * 17))
        .map(|i| f32::from(i % 19).mul_add(0.125, -1.0))
        .collect();
    let rhs: Vec<f32> = (0_u16..(2 * 17 * 19))
        .map(|i| f32::from(i % 23).mul_add(0.25, -2.0))
        .collect();
    let ref_scalar = batched_tiled_gemm_f32_with_isa(
        &lhs,
        &rhs,
        2,
        13,
        17,
        19,
        Some(SimdIsaLevel::ScalarPortable),
    );
    for level in [
        SimdIsaLevel::ScalarPortable,
        SimdIsaLevel::Aarch64Neon,
        SimdIsaLevel::Aarch64NeonBf16,
        SimdIsaLevel::X86Avx2Fma,
        SimdIsaLevel::X86Avx512Fma,
        SimdIsaLevel::X86Avx512Bf16,
        SimdIsaLevel::X86Avx512Fp16Fp8,
        SimdIsaLevel::X86AmxBf16,
        SimdIsaLevel::WasmSimd128,
    ] {
        assert_eq!(SimdIsaLevel::detect_with_override(Some(level)), level);
        let candidate = batched_tiled_gemm_f32_with_isa(&lhs, &rhs, 2, 13, 17, 19, Some(level));
        assert_eq!(candidate.len(), ref_scalar.len());
        for (a, b) in candidate.iter().zip(ref_scalar.iter()) {
            assert!((a - b).abs() <= 1e-4);
        }
    }
}

#[test]
fn test_tiled_gemm_f32_and_f64_edge_cases_and_throughput() {
    assert_eq!(batched_tiled_gemm_f32(&[], &[], 0, 4, 4, 4), [] as [f32; 0]);
    assert_eq!(batched_tiled_gemm_f32(&[], &[], 1, 2, 0, 2), vec![0.0; 4]);
    assert_eq!(batched_tiled_gemm_f64(&[], &[], 0, 4, 4, 4), [] as [f64; 0]);
    assert_eq!(batched_tiled_gemm_f64(&[], &[], 1, 2, 0, 2), vec![0.0; 4]);
    assert_eq!(
        pack_permuted_nd::<f32>(&[], &[0, 4], &[1, 0]),
        [] as [f32; 0]
    );

    let short_f32 = batched_tiled_gemm_f32(&[1.0, 2.0], &[3.0], 1, 2, 2, 2);
    assert_eq!(short_f32, vec![3.0, 0.0, 0.0, 0.0]);
    let short_f64 = batched_tiled_gemm_f64(&[1.0, 2.0], &[3.0], 1, 2, 2, 2);
    assert_eq!(short_f64, vec![3.0, 0.0, 0.0, 0.0]);

    let a64: Vec<f64> = (0..(67 * 69)).map(|i| f64::from(i % 7) * 0.25).collect();
    let b64: Vec<f64> = (0..(69 * 71)).map(|i| f64::from(i % 5) * 0.5).collect();
    let c64 = batched_tiled_gemm_f64(&a64, &b64, 1, 67, 69, 71);
    assert_eq!(c64.len(), 67 * 71);
    let c64_par = batched_tiled_gemm_f64(
        &vec![1.0_f64; 65_536],
        &vec![0.5_f64; 65_536],
        1,
        256,
        256,
        256,
    );
    assert!(c64_par.first().is_some_and(|&v| (v - 128.0).abs() < 1e-6));
    assert_eq!(
        batched_tiled_gemm_f32(&vec![1.0_f32; 256], &vec![1.0_f32; 65_536], 1, 1, 256, 256).len(),
        256
    );
    assert_eq!(
        batched_tiled_gemm_f64(&vec![1.0_f64; 256], &vec![1.0_f64; 65_536], 1, 1, 256, 256).len(),
        256
    );
    // Parallel multi-batch (`batch > 1`, `PackedF32` & `StridedBytesToF32` paths)
    let mb_f32 = batched_tiled_gemm_f32(
        &vec![1.0_f32; 2 * 128 * 128],
        &vec![0.5_f32; 2 * 128 * 128],
        2,
        128,
        128,
        128,
    );
    assert!(mb_f32.first().is_some_and(|&v| (v - 64.0).abs() < 1e-4));
    let multi_batch_fp8 = batched_strided_gemm_bytes_with_isa(
        ElementType::F8E4M3Fn,
        &vec![0x38_u8; 2 * 128 * 128],
        &vec![0x38_u8; 2 * 128 * 128],
        2,
        128,
        128,
        128,
        [16_384, 128, 1],
        [16_384, 128, 1],
        None,
    );
    assert_eq!(multi_batch_fp8.len(), 2 * 128 * 128);

    // Shared-B `batch == 1, active_shards >= 3` byte-streaming FP8 + BF16 paths
    let sb_fp8 = batched_strided_gemm_bytes_with_isa(
        ElementType::F8E4M3Fn,
        &vec![0x38_u8; 256 * 256],
        &vec![0x38_u8; 256 * 256],
        1,
        256,
        256,
        256,
        [65_536, 256, 1],
        [65_536, 256, 1],
        None,
    );
    assert_eq!(sb_fp8.len(), 65_536);
}

#[test]
fn test_tiled_gemm_byte_codecs_and_large_matrices() {
    assert_eq!(
        pack_permuted_nd(&[1.0_f32], &[2, 2], &[0, 1]),
        vec![1.0, 0.0, 0.0, 0.0]
    );

    let bf_bytes = pack_f32_to_bytes(ElementType::Bf16, &[f32::NAN, 1.5, -2.25]);
    let bf_unpacked = unpack_bytes_to_f32(ElementType::Bf16, &bf_bytes);
    assert!(bf_unpacked.first().is_some_and(|v| v.is_nan()));
    assert!(bf_unpacked.get(1).is_some_and(|&v| (v - 1.5).abs() < 1e-3));
    assert_eq!(unpack_bytes_to_f32(ElementType::F8E4M3Fn, &[0x38]).len(), 1);
    assert_eq!(unpack_bytes_to_f32(ElementType::F8E5M2, &[0x3c]).len(), 1);
    let s32_bytes = pack_f32_to_bytes(ElementType::S32, &[3.0, -4.0]);
    assert_eq!(
        unpack_bytes_to_f32(ElementType::S32, &s32_bytes),
        vec![3.0, -4.0]
    );

    let n256 = 256_usize;
    let lhs_256: Vec<f32> = (0_u32..65_536)
        .map(|i| f32::from(u16::try_from(i % 13).unwrap_or(0)) * 0.1)
        .collect();
    let rhs_256: Vec<f32> = (0_u32..65_536)
        .map(|i| f32::from(u16::try_from(i % 11).unwrap_or(0)) * 0.1)
        .collect();
    let out_256 = batched_tiled_gemm_f32(&lhs_256, &rhs_256, 1, n256, n256, n256);
    let mut ref_00 = 0.0_f32;
    for ki in 0..n256 {
        let lv = lhs_256.get(ki).copied().unwrap_or(0.0);
        let rv = rhs_256.get(ki * n256).copied().unwrap_or(0.0);
        ref_00 = lv.mul_add(rv, ref_00);
    }
    assert!(out_256.first().is_some_and(|&v| (v - ref_00).abs() < 1e-3));

    let n1024 = 1024_usize;
    let lhs_1024 = vec![1.0_f32; n1024 * n1024];
    let rhs_1024 = vec![0.5_f32; n1024 * n1024];
    let out_1024 = batched_tiled_gemm_f32(&lhs_1024, &rhs_1024, 1, n1024, n1024, n1024);
    assert!(out_1024.first().is_some_and(|&v| (v - 512.0).abs() < 1e-3));
    assert!(out_1024.last().is_some_and(|&v| (v - 512.0).abs() < 1e-3));
}

#[test]
fn test_eval_dot_general_bytes_fast_and_permuted_axes() {
    let sh_a = Shape {
        element_type: ElementType::F32,
        dims: vec![2, 3, 4],
        dynamic_dims: vec![false; 3],
        layout: MemoryLayout::default_tpu_tiled(3),
    };
    let sh_b = Shape {
        element_type: ElementType::F32,
        dims: vec![2, 5, 4],
        dynamic_dims: vec![false; 3],
        layout: MemoryLayout::default_tpu_tiled(3),
    };
    let attrs = InstructionAttrs {
        input_shapes: vec![sh_a.clone(), sh_b.clone()],
        dot_lhs_batch_dims: vec![0],
        dot_rhs_batch_dims: vec![0],
        dot_lhs_contracting_dims: vec![2],
        dot_rhs_contracting_dims: vec![2],
        ..InstructionAttrs::default()
    };
    let a_f32: Vec<f32> = (0_u16..24).map(f32::from).collect();
    let b_f32: Vec<f32> = (0_u16..40).map(|i| f32::from(i % 7)).collect();
    let a_bytes = pack_f32_to_bytes(ElementType::F32, &a_f32);
    let b_bytes = pack_f32_to_bytes(ElementType::F32, &b_f32);

    assert!(
        eval_dot_general_bytes_fast(
            ElementType::F64,
            ElementType::F64,
            &a_bytes,
            &b_bytes,
            &attrs
        )
        .is_none()
    );
    assert!(
        eval_dot_general_bytes_fast(
            ElementType::F32,
            ElementType::F64,
            &a_bytes,
            &b_bytes,
            &attrs
        )
        .is_none()
    );
    let empty_attrs = InstructionAttrs::default();
    assert!(
        eval_dot_general_bytes_fast(
            ElementType::F32,
            ElementType::F32,
            &a_bytes,
            &b_bytes,
            &empty_attrs
        )
        .is_none()
    );

    let fast_out = eval_dot_general_bytes_fast(
        ElementType::F32,
        ElementType::F32,
        &a_bytes,
        &b_bytes,
        &attrs,
    );
    assert!(fast_out.is_some());
    let a_f64: Vec<f64> = a_f32.iter().map(|&v| f64::from(v)).collect();
    let b_f64: Vec<f64> = b_f32.iter().map(|&v| f64::from(v)).collect();
    let nd_f32 = eval_dot_general_nd_tiled(ElementType::F32, &a_f64, &b_f64, &sh_a, &sh_b, &attrs);
    assert_eq!(fast_out.as_deref(), Some(nd_f32.as_slice()));

    let nd_f64 = eval_dot_general_nd_tiled(ElementType::F64, &a_f64, &b_f64, &sh_a, &sh_b, &attrs);
    assert_eq!(nd_f64.len(), 2 * 3 * 5 * 8);
}

#[test]
#[allow(clippy::similar_names)]
fn test_eval_convolution_nd_tiled_f32_and_f64_groups_dilation_reversal() {
    let lhs_sh = Shape {
        element_type: ElementType::F32,
        dims: vec![2, 4, 4],
        dynamic_dims: vec![false; 3],
        layout: MemoryLayout::default_tpu_tiled(3),
    };
    let rhs_sh = Shape {
        element_type: ElementType::F32,
        dims: vec![2, 2, 4],
        dynamic_dims: vec![false; 3],
        layout: MemoryLayout::default_tpu_tiled(3),
    };
    let attrs_fg = InstructionAttrs {
        input_shapes: vec![lhs_sh.clone(), rhs_sh.clone()],
        pad_edge_low: vec![1],
        pad_edge_high: vec![1],
        lhs_dilation: vec![2],
        rhs_dilation: vec![2],
        window_strides: vec![1],
        feature_group_count: 2,
        batch_group_count: 1,
        conv_dim_numbers: Some([0, 2, 1, 2, 0, 2]),
        conv_input_spatial_dims: vec![1],
        conv_kernel_spatial_dims: vec![0],
        conv_output_spatial_dims: vec![1],
        ..InstructionAttrs::default()
    };
    let v0: Vec<f64> = (0..32).map(|i| f64::from(i) * 0.25).collect();
    let v1: Vec<f64> = (0..16).map(|i| f64::from(i + 1) * 0.5).collect();
    let out_f32 =
        eval_convolution_nd_tiled(ElementType::F32, &v0, &v1, &lhs_sh, &rhs_sh, &attrs_fg);
    let out_f64 =
        eval_convolution_nd_tiled(ElementType::F64, &v0, &v1, &lhs_sh, &rhs_sh, &attrs_fg);
    let u32_vals = ElementType::F32.unpack_to_f64_vec(&out_f32);
    let u64_vals = ElementType::F64.unpack_to_f64_vec(&out_f64);
    assert_eq!(u32_vals.len(), u64_vals.len());
    for (a, b) in u32_vals.iter().zip(u64_vals.iter()) {
        assert!((a - b).abs() < 1e-4);
    }

    let rhs_bg_sh = Shape {
        element_type: ElementType::F32,
        dims: vec![2, 4, 2],
        dynamic_dims: vec![false; 3],
        layout: MemoryLayout::default_tpu_tiled(3),
    };
    let attrs_bg = InstructionAttrs {
        input_shapes: vec![lhs_sh.clone(), rhs_bg_sh.clone()],
        output_shape: Some(Shape {
            element_type: ElementType::F32,
            dims: vec![1, 3, 2],
            dynamic_dims: vec![false; 3],
            layout: MemoryLayout::default_tpu_tiled(3),
        }),
        feature_group_count: 1,
        batch_group_count: 2,
        ..InstructionAttrs::default()
    };
    let out_bg_f32 =
        eval_convolution_nd_tiled(ElementType::F32, &v0, &v1, &lhs_sh, &rhs_bg_sh, &attrs_bg);
    let out_bg_f64 =
        eval_convolution_nd_tiled(ElementType::F64, &v0, &v1, &lhs_sh, &rhs_bg_sh, &attrs_bg);
    assert_eq!(out_bg_f32.len() * 2, out_bg_f64.len());

    let rhs_c1 = Shape {
        element_type: ElementType::F32,
        dims: vec![2, 2, 1],
        dynamic_dims: vec![false; 3],
        layout: MemoryLayout::default_tpu_tiled(3),
    };
    let attrs_c1 = InstructionAttrs {
        input_shapes: vec![lhs_sh.clone(), rhs_c1.clone()],
        feature_group_count: 2,
        batch_group_count: 1,
        ..InstructionAttrs::default()
    };
    let _ = eval_convolution_nd_tiled(ElementType::F32, &v0, &v1, &lhs_sh, &rhs_c1, &attrs_c1);
    let _ = eval_convolution_nd_tiled(ElementType::F64, &v0, &v1, &lhs_sh, &rhs_c1, &attrs_c1);
}

#[test]
#[allow(clippy::too_many_lines)]
fn test_phase6_precision_config_modes_gemm_conv_and_frontends() {
    assert!(round_f32_to_bf16_rne(f32::NAN).is_nan());
    assert_eq!(round_f32_to_bf16_rne(0.0).to_bits(), 0.0_f32.to_bits());
    assert_eq!(round_f32_to_bf16_rne(-0.0).to_bits(), (-0.0_f32).to_bits());
    assert_eq!(round_f32_to_bf16_rne(f32::INFINITY), f32::INFINITY);
    assert_eq!(round_f32_to_bf16_rne(f32::NEG_INFINITY), f32::NEG_INFINITY);
    assert_eq!(
        round_f32_to_bf16_rne(f32::from_bits(0x3F80_8000)).to_bits(),
        0x3F80_0000
    );
    assert_eq!(
        round_f32_to_bf16_rne(f32::from_bits(0x3F81_8000)).to_bits(),
        0x3F82_0000
    );

    let (pi_hi, pi_lo) = split_f32_to_bf16_hi_lo(std::f32::consts::PI);
    assert!((pi_hi + pi_lo - std::f32::consts::PI).abs() <= 1e-4);
    let (inf_hi, inf_lo) = split_f32_to_bf16_hi_lo(f32::INFINITY);
    assert_eq!(inf_hi, f32::INFINITY);
    assert_eq!(inf_lo, 0.0);
    let (nan_hi, nan_lo) = split_f32_to_bf16_hi_lo(f32::NAN);
    assert!(nan_hi.is_nan());
    assert_eq!(nan_lo, 0.0);

    let m = 16_usize;
    let k = 32_usize;
    let n = 16_usize;
    let lhs: Vec<f32> = (0_u32..512)
        .map(|i| {
            let s = f32::from(u16::try_from((i * 37 + 11) % 251).unwrap_or(0));
            (s - 125.0) * 0.013_719_3_f32
        })
        .collect();
    let rhs: Vec<f32> = (0_u32..512)
        .map(|i| {
            let s = f32::from(u16::try_from((i * 53 + 7) % 241).unwrap_or(0));
            (s - 120.0) * 0.017_311_9_f32
        })
        .collect();
    let lhs_f64: Vec<f64> = lhs.iter().copied().map(f64::from).collect();
    let rhs_f64: Vec<f64> = rhs.iter().copied().map(f64::from).collect();
    let exact_f64 = batched_tiled_gemm_f64(&lhs_f64, &rhs_f64, 1, m, k, n);
    let lhs_bf16_ref: Vec<f64> = lhs
        .iter()
        .copied()
        .map(|x| f64::from(round_f32_to_bf16_rne(x)))
        .collect();
    let rhs_bf16_ref: Vec<f64> = rhs
        .iter()
        .copied()
        .map(|x| f64::from(round_f32_to_bf16_rne(x)))
        .collect();
    let mxu_bf16_ref = batched_tiled_gemm_f64(&lhs_bf16_ref, &rhs_bf16_ref, 1, m, k, n);

    let c_def = batched_tiled_gemm_f32_with_precision(
        &lhs,
        &rhs,
        1,
        m,
        k,
        n,
        PrecisionMode::DefaultBf16,
        None,
    );
    let c_high = batched_tiled_gemm_f32_with_precision(
        &lhs,
        &rhs,
        1,
        m,
        k,
        n,
        PrecisionMode::HighBf16ThreePass,
        None,
    );
    let c_highest = batched_tiled_gemm_f32_with_precision(
        &lhs,
        &rhs,
        1,
        m,
        k,
        n,
        PrecisionMode::HighestF32,
        None,
    );
    let c_exact = batched_tiled_gemm_f32_with_precision(
        &lhs,
        &rhs,
        1,
        m,
        k,
        n,
        PrecisionMode::ExactF64,
        None,
    );

    let max_delta_def_vs_mxu = c_def
        .iter()
        .zip(&mxu_bf16_ref)
        .map(|(&a, &b)| (f64::from(a) - b).abs())
        .fold(0.0_f64, f64::max);
    let max_delta_highest_vs_mxu = c_highest
        .iter()
        .zip(&mxu_bf16_ref)
        .map(|(&a, &b)| (f64::from(a) - b).abs())
        .fold(0.0_f64, f64::max);
    let max_delta_high_vs_exact = c_high
        .iter()
        .zip(&exact_f64)
        .map(|(&a, &b)| (f64::from(a) - b).abs())
        .fold(0.0_f64, f64::max);
    let max_delta_highest_vs_exact = c_highest
        .iter()
        .zip(&exact_f64)
        .map(|(&a, &b)| (f64::from(a) - b).abs())
        .fold(0.0_f64, f64::max);
    let max_delta_exact = c_exact
        .iter()
        .zip(&exact_f64)
        .map(|(&a, &b)| (f64::from(a) - b).abs())
        .fold(0.0_f64, f64::max);

    assert!(max_delta_def_vs_mxu <= 1e-5);
    assert!(max_delta_highest_vs_mxu > max_delta_def_vs_mxu * 100.0);
    assert!(max_delta_high_vs_exact <= 1e-4);
    assert!(max_delta_highest_vs_exact <= 1e-5);
    assert!(max_delta_exact <= 1e-6);

    let sh_a = Shape {
        element_type: ElementType::F32,
        dims: vec![16, 32],
        dynamic_dims: vec![false; 2],
        layout: MemoryLayout::default_tpu_tiled(2),
    };
    let sh_b = Shape {
        element_type: ElementType::F32,
        dims: vec![32, 16],
        dynamic_dims: vec![false; 2],
        layout: MemoryLayout::default_tpu_tiled(2),
    };
    let lhs_bytes = pack_f32_to_bytes(ElementType::F32, &lhs);
    let rhs_bytes = pack_f32_to_bytes(ElementType::F32, &rhs);
    for mode in [
        PrecisionMode::DefaultBf16,
        PrecisionMode::HighBf16ThreePass,
        PrecisionMode::HighestF32,
        PrecisionMode::ExactF64,
    ] {
        let attrs = InstructionAttrs {
            input_shapes: vec![sh_a.clone(), sh_b.clone()],
            dot_lhs_contracting_dims: vec![1],
            dot_rhs_contracting_dims: vec![0],
            precision_mode: mode,
            ..InstructionAttrs::default()
        };
        let fast = eval_dot_general_bytes_fast(
            ElementType::F32,
            ElementType::F32,
            &lhs_bytes,
            &rhs_bytes,
            &attrs,
        );
        let nd =
            eval_dot_general_nd_tiled(ElementType::F32, &lhs_f64, &rhs_f64, &sh_a, &sh_b, &attrs);
        assert_eq!(fast.as_ref().map(Vec::len), Some(nd.len()));
    }

    let par_b = vec![0_u8; 64 * 64 * 4];
    let par_out = batched_strided_gemm_bytes_with_precision(
        ElementType::F32,
        &par_b,
        &par_b,
        1,
        64,
        64,
        64,
        [4096, 64, 1],
        [4096, 64, 1],
        PrecisionMode::DefaultBf16,
        None,
    );
    assert_eq!(par_out.len(), 4096);
    let par_bf16 = vec![0_u8; 256 * 256 * 2];
    let par_bf16_out = batched_strided_gemm_bytes_with_precision(
        ElementType::Bf16,
        &par_bf16,
        &par_bf16,
        1,
        256,
        256,
        256,
        [65_536, 256, 1],
        [65_536, 256, 1],
        PrecisionMode::DefaultBf16,
        None,
    );
    assert_eq!(par_bf16_out.len(), 65_536);

    let sh_bf16 = Shape {
        element_type: ElementType::Bf16,
        dims: vec![2, 2],
        dynamic_dims: vec![false; 2],
        layout: MemoryLayout::default_tpu_tiled(2),
    };
    let bf_attrs = InstructionAttrs {
        input_shapes: vec![sh_bf16.clone(), sh_bf16.clone()],
        dot_lhs_contracting_dims: vec![1],
        dot_rhs_contracting_dims: vec![0],
        precision_mode: PrecisionMode::DefaultBf16,
        ..InstructionAttrs::default()
    };
    let bf_nd = eval_dot_general_nd_tiled(
        ElementType::Bf16,
        &[1.0, 2.0, 3.0, 4.0],
        &[1.0, 0.0, 0.0, 1.0],
        &sh_bf16,
        &sh_bf16,
        &bf_attrs,
    );
    assert_eq!(bf_nd.len(), 8);

    let conv_in_sh = Shape {
        element_type: ElementType::F32,
        dims: vec![1, 4, 2],
        dynamic_dims: vec![false; 3],
        layout: MemoryLayout::default_tpu_tiled(3),
    };
    let conv_ker_sh = Shape {
        element_type: ElementType::F32,
        dims: vec![2, 2, 2],
        dynamic_dims: vec![false; 3],
        layout: MemoryLayout::default_tpu_tiled(3),
    };
    let lhs8 = lhs_f64.get(..8).unwrap_or(&[]);
    let rhs8 = rhs_f64.get(..8).unwrap_or(&[]);
    for cmode in [
        PrecisionMode::DefaultBf16,
        PrecisionMode::HighBf16ThreePass,
        PrecisionMode::HighestF32,
        PrecisionMode::ExactF64,
    ] {
        let cattrs = InstructionAttrs {
            input_shapes: vec![conv_in_sh.clone(), conv_ker_sh.clone()],
            precision_mode: cmode,
            ..InstructionAttrs::default()
        };
        let cout = eval_convolution_nd_tiled(
            ElementType::F32,
            lhs8,
            rhs8,
            &conv_in_sh,
            &conv_ker_sh,
            &cattrs,
        );
        assert_eq!(cout.len(), 3 * 2 * 4);
    }
    let conv_bf_sh = Shape {
        element_type: ElementType::Bf16,
        dims: vec![1, 4, 2],
        dynamic_dims: vec![false; 3],
        layout: MemoryLayout::default_tpu_tiled(3),
    };
    let cattrs_bf = InstructionAttrs {
        input_shapes: vec![conv_bf_sh.clone(), conv_ker_sh.clone()],
        ..InstructionAttrs::default()
    };
    let cout_bf = eval_convolution_nd_tiled(
        ElementType::Bf16,
        lhs8,
        rhs8,
        &conv_bf_sh,
        &conv_ker_sh,
        &cattrs_bf,
    );
    assert_eq!(cout_bf.len(), 3 * 2 * 2);

    let v_sqrt30 = 30.0_f32.sqrt();
    let outer_k1 = batched_tiled_gemm_f32_with_precision(
        &[v_sqrt30, 2.0],
        &[v_sqrt30, 2.0],
        1,
        2,
        1,
        2,
        PrecisionMode::DefaultBf16,
        None,
    );
    assert!(outer_k1.first().is_some_and(|&v| (v - 30.0).abs() < 1e-5));
    let v_bytes = pack_f32_to_bytes(ElementType::F32, &[v_sqrt30, 2.0]);
    let outer_k1_strided = batched_strided_gemm_bytes_with_precision(
        ElementType::F32,
        &v_bytes,
        &v_bytes,
        1,
        2,
        1,
        2,
        [2, 1, 1],
        [2, 2, 1],
        PrecisionMode::DefaultBf16,
        None,
    );
    assert!(
        outer_k1_strided
            .first()
            .is_some_and(|&v| (v - 30.0).abs() < 1e-5)
    );

    let dw_ker_sh = Shape {
        element_type: ElementType::F32,
        dims: vec![2, 1, 2],
        dynamic_dims: vec![false; 3],
        layout: MemoryLayout::default_tpu_tiled(3),
    };
    let dw_attrs = InstructionAttrs {
        input_shapes: vec![conv_in_sh.clone(), dw_ker_sh.clone()],
        feature_group_count: 2,
        precision_mode: PrecisionMode::DefaultBf16,
        ..InstructionAttrs::default()
    };
    let rhs4 = rhs_f64.get(..4).unwrap_or(&[]);
    let dw_out = eval_convolution_nd_tiled(
        ElementType::F32,
        lhs8,
        rhs4,
        &conv_in_sh,
        &dw_ker_sh,
        &dw_attrs,
    );
    assert_eq!(dw_out.len(), 3 * 2 * 4);

    // Phase 5 §8.2: Trillium (`V6eHardwareEup`) 8-sublane pairwise systolic conv reduction (`SAME` padding + groups)
    {
        let _v6_guard =
            ScopedVpuTranscendentalProfile::enter(VpuTranscendentalProfile::V6eHardwareEup);
        let lhs_2d = Shape {
            element_type: ElementType::F32,
            dims: vec![1, 6, 6, 2],
            dynamic_dims: vec![false; 4],
            layout: MemoryLayout::default_tpu_tiled(4),
        };
        let rhs_2d = Shape {
            element_type: ElementType::F32,
            dims: vec![3, 3, 2, 2],
            dynamic_dims: vec![false; 4],
            layout: MemoryLayout::default_tpu_tiled(4),
        };
        let v0_72: Vec<f64> = (0..72)
            .map(|i| f64::from(f32::from(u16::try_from(i).unwrap_or(0)) * 0.1_f32))
            .collect();
        let v1_36: Vec<f64> = (0..36)
            .map(|i| {
                let prod = f32::from(u16::try_from(i).unwrap_or(0)) * 0.05_f32;
                f64::from(prod - 0.4_f32)
            })
            .collect();
        let same_attrs = InstructionAttrs {
            input_shapes: vec![lhs_2d.clone(), rhs_2d.clone()],
            pad_edge_low: vec![1, 1],
            pad_edge_high: vec![1, 1],
            window_strides: vec![1, 1],
            precision_mode: PrecisionMode::DefaultBf16,
            ..InstructionAttrs::default()
        };
        let v6_same_bytes = eval_convolution_nd_tiled(
            ElementType::F32,
            &v0_72,
            &v1_36,
            &lhs_2d,
            &rhs_2d,
            &same_attrs,
        );
        assert_eq!(v6_same_bytes.len(), 36 * 2 * 4);
        let elem_15 = v6_same_bytes
            .get(15 * 4..16 * 4)
            .and_then(|s| s.first_chunk::<4>())
            .copied()
            .map(u32::from_le_bytes);
        assert_eq!(elem_15, Some(0x41b1_b90c));

        // Cover `f_groups > 1` (`k_c_in = 2`, not depthwise) and `b_groups > 1` under `V6eHardwareEup`
        let fg_lhs = Shape {
            element_type: ElementType::F32,
            dims: vec![2, 3, 4],
            dynamic_dims: vec![false; 3],
            layout: MemoryLayout::default_tpu_tiled(3),
        };
        let fg_rhs = Shape {
            element_type: ElementType::F32,
            dims: vec![2, 2, 4],
            dynamic_dims: vec![false; 3],
            layout: MemoryLayout::default_tpu_tiled(3),
        };
        let fg_v0 = vec![0.25_f64; 24];
        let fg_v1 = vec![0.5_f64; 16];
        let fg_attrs = InstructionAttrs {
            input_shapes: vec![fg_lhs.clone(), fg_rhs.clone()],
            feature_group_count: 2,
            precision_mode: PrecisionMode::DefaultBf16,
            ..InstructionAttrs::default()
        };
        let fg_out = eval_convolution_nd_tiled(
            ElementType::F32,
            &fg_v0,
            &fg_v1,
            &fg_lhs,
            &fg_rhs,
            &fg_attrs,
        );
        assert_eq!(fg_out.len(), 2 * 2 * 4 * 4);

        let bg_rhs = Shape {
            element_type: ElementType::F32,
            dims: vec![2, 4, 4],
            dynamic_dims: vec![false; 3],
            layout: MemoryLayout::default_tpu_tiled(3),
        };
        let bg_v1 = vec![0.5_f64; 32];
        let batch_grp_attrs = InstructionAttrs {
            input_shapes: vec![fg_lhs.clone(), bg_rhs.clone()],
            batch_group_count: 2,
            precision_mode: PrecisionMode::DefaultBf16,
            ..InstructionAttrs::default()
        };
        let bg_out = eval_convolution_nd_tiled(
            ElementType::F32,
            &fg_v0,
            &bg_v1,
            &fg_lhs,
            &bg_rhs,
            &batch_grp_attrs,
        );
        assert_eq!(bg_out.len(), 2 * 4 * 4);
    }
}
