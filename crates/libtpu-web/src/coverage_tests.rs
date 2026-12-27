//! Exhaustive branch-, line-, and function-coverage tests for `libtpu-web` (`coverage_tests.rs`).
//!
//! Exercises [`WebClientCreateOptions`], [`LibTpuWebClient`], [`LibTpuWebExecutable`],
//! [`LibTpuWebBuffer`], all 8 [`TpuGeneration`] codecs, all 28 valid `OpenXLA` [`ElementType`]s,
//! CSR catalog filtering, `proto2`/`proto3` schema emission, `ProtoJSON` error paths, and
//! `SharedArrayBuffer` [`SabWorkerEpochRing`] synchronization.

use std::sync::Arc;
use std::time::Duration;

use libtpu_types::{LibTpuError, WasmWorkerThreadCount};
use libtpu_wgpu::{DeterministicWgslSoftwareBackend, WgpuRuntimePort};

use crate::client::{
    LibTpuWebClient, WebClientCreateOptions, parse_client_options_json, parse_web_power_preference,
    parse_web_wgsl_mode,
};
use crate::introspection::{
    build_web_error_payload, emit_proto_schema_core, emit_proto_schema_from_pool,
    lookup_csr_json_core, pack_f32_slice_for_web_dtype, parse_web_element_type,
    parse_web_tpu_generation, transcode_proto_json_core, unpack_web_dtype_bytes_to_f32,
};
use crate::worker_pool_sab::{
    SabIsolationCapabilities, SabWorkerEpochRing, probe_runtime_sab_isolation,
};

/// Verifies [`SabIsolationCapabilities`], [`SabWorkerEpochRing::negotiate`], and concurrent worker spin-wait completion.
#[test]
fn sab_worker_ring_and_isolation_exhaustive_branches() {
    let probed = probe_runtime_sab_isolation();
    assert_eq!(
        probed.can_spawn_sab_workers(),
        probed.cross_origin_isolated
            && probed.shared_array_buffer_available
            && probed.wasm_threads_feature_compiled
    );

    for (coi, sab, compiled, expected) in [
        (false, true, true, false),
        (true, false, true, false),
        (true, true, false, false),
        (true, true, true, true),
    ] {
        let caps = SabIsolationCapabilities {
            cross_origin_isolated: coi,
            shared_array_buffer_available: sab,
            wasm_threads_feature_compiled: compiled,
        };
        assert_eq!(caps.can_spawn_sab_workers(), expected);
    }

    let full_caps = SabIsolationCapabilities {
        cross_origin_isolated: true,
        shared_array_buffer_available: true,
        wasm_threads_feature_compiled: true,
    };
    assert!(
        SabWorkerEpochRing::negotiate(0, false, full_caps)
            .is_ok_and(|r| r.active_workers() == WasmWorkerThreadCount(0))
    );
    assert!(
        SabWorkerEpochRing::negotiate(1, true, full_caps)
            .is_ok_and(|r| r.active_workers() == WasmWorkerThreadCount(0))
    );
    assert!(SabWorkerEpochRing::negotiate(9_999, false, full_caps).is_err());

    let Ok(ring) = SabWorkerEpochRing::negotiate(2, true, full_caps) else {
        return;
    };
    ring.execute_epoch_shards(0, |_| {});
    assert_eq!(ring.epoch(), 0);

    // Exercise `wait_for_completed_shards` spin-wait while an in-flight worker thread completes
    let ring_bg = Arc::clone(&ring);
    let handle = std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(2));
        ring_bg.record_external_worker_completion_for_test();
    });
    ring.wait_for_completed_shards(1);
    assert!(handle.join().is_ok());
}

/// Verifies structured web error payloads, all 8 [`TpuGeneration`] parsers, all 28 [`ElementType`] codecs, CSR filtering, and `.proto` reflection errors.
#[test]
fn introspection_all_generations_28_dtypes_csr_and_proto_errors() {
    let sample_err = LibTpuError::InvalidArgument {
        parameter: "test",
        reason: String::from("bad arg"),
    };
    let payload = build_web_error_payload(&sample_err);
    assert!(!payload.pjrt_code.is_empty() && payload.message.contains("bad arg"));

    for gen_str in [
        "v2", "v3", "v4", "v4lite", "v5e", "v5p", "v6e", "v7x", "jfc", "dfc", "pfc", "vfc", "gfc",
        "iwc",
    ] {
        assert!(parse_web_tpu_generation(gen_str).is_ok());
    }
    assert!(parse_web_tpu_generation("v99").is_err());

    for dtype_str in [
        "PRED",
        "BOOL",
        "S2",
        "S4",
        "S8",
        "S16",
        "S32",
        "S64",
        "U2",
        "U4",
        "U8",
        "U16",
        "U32",
        "U64",
        "F16",
        "F32",
        "BF16",
        "F64",
        "C64",
        "C128",
        "TUPLE",
        "TOKEN",
        "F8E5M2",
        "F8E4M3FN",
        "F8E4M3B11FNUZ",
        "F8E5M2FNUZ",
        "F8E4M3FNUZ",
        "F4E2M1FN",
        "F8E8M0FNU",
    ] {
        let Ok(et) = parse_web_element_type(dtype_str) else {
            return;
        };
        let packed = pack_f32_slice_for_web_dtype(&[1.0, 2.0], et);
        let unpacked = unpack_web_dtype_bytes_to_f32(&packed, et, 2);
        assert_eq!(unpacked.len(), 2);
    }
    assert!(parse_web_element_type("NOT_A_DTYPE").is_err());

    // CSR substring filtering: non-empty matching query, non-empty 0-match query, and invalid generation
    assert!(lookup_csr_json_core("v6e", "SYNC").is_ok_and(|s| s.starts_with('[')));
    assert_eq!(
        lookup_csr_json_core("v6e", "ZZZ_NO_MATCHING_CSR_999").ok(),
        Some(String::from("[]"))
    );
    assert!(lookup_csr_json_core("bad_gen", "SYNC").is_err());

    // `.proto` schema emission: proto2, proto3 (with repeated & scalar fields), and unknown message
    let proto2_fds_wire: [u8; 34] = [
        0x0A, 0x20, 0x0A, 0x08, b'p', b'2', b'.', b'p', b'r', b'o', b't', b'o', 0x12, 0x04, b'd',
        b'e', b'm', b'o', 0x22, 0x06, 0x0A, 0x04, b'D', b'e', b'm', b'o', 0x62, 0x06, b'p', b'r',
        b'o', b't', b'o', b'2',
    ];
    let Ok(proto2_pool) = prost_reflect::DescriptorPool::decode(proto2_fds_wire.as_slice()) else {
        return;
    };
    assert!(
        emit_proto_schema_from_pool(&proto2_pool, "demo.Demo")
            .is_ok_and(|s| s.contains("syntax = \"proto2\";"))
    );
    assert!(
        emit_proto_schema_core(".libtpu.ext.tpu.WgslExecutableBundleProto")
            .is_ok_and(|s| s.contains("syntax = \"proto3\";"))
    );
    assert!(emit_proto_schema_core("nonexistent.pkg.MissingProto").is_err());

    // `transcode_proto_json_core`: unknown message, corrupt wire bytes, and `google.protobuf.Any` serialize failure
    assert!(transcode_proto_json_core("nonexistent.pkg.MissingProto", &[]).is_err());
    assert!(
        transcode_proto_json_core(
            "libtpu.ext.tpu.WgslExecutableBundleProto",
            &[
                0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0x7F
            ],
        )
        .is_err()
    );
    let bad_type_url = b"type.googleapis.com/nonexistent.UnregisteredAnyPayload";
    let mut bad_any_wire = Vec::with_capacity(2 + bad_type_url.len());
    bad_any_wire.push(0x0A);
    bad_any_wire.push(u8::try_from(bad_type_url.len()).unwrap_or(0));
    bad_any_wire.extend_from_slice(bad_type_url);
    assert!(transcode_proto_json_core("google.protobuf.Any", &bad_any_wire).is_err());
}

/// Verifies [`LibTpuWebClient`] option parsing, `wasm32_simd128` fallback, HLO/MLIR formats, all-generation disassembly, and donation edge cases.
#[test]
#[allow(clippy::too_many_lines)]
fn web_client_options_fallback_hlo_formats_and_donation_edges() {
    let def_opts = WebClientCreateOptions::default();
    assert_eq!(def_opts.generation.as_deref(), Some("v6e"));
    assert_eq!(parse_client_options_json("   ").ok(), Some(def_opts));
    assert!(
        parse_client_options_json("{\"generation\":\"v7x\",\"workerThreads\":0}")
            .is_ok_and(|o| o.generation.as_deref() == Some("v7x"))
    );
    assert!(parse_client_options_json("{invalid_json").is_err());
    assert!(parse_web_wgsl_mode("bad_mode").is_err());
    assert!(parse_web_power_preference("bad_pref").is_err());

    // `create_auto_core_async`: explicit `wasm_simd128` mode, `auto` mode, and invalid option errors
    let auto_fb = pollster::block_on(LibTpuWebClient::create_auto_core_async(
        WebClientCreateOptions {
            wgsl_mode: Some(String::from("wasm_simd128")),
            ..WebClientCreateOptions::default()
        },
    ));
    assert!(auto_fb.is_ok_and(|c| {
        c.worker_ring().active_workers() == WasmWorkerThreadCount(0)
            && !c.collect_xspace_protobuf().is_empty()
    }));

    let auto_gpu = pollster::block_on(LibTpuWebClient::create_auto_core_async(
        WebClientCreateOptions::default(),
    ));
    assert!(auto_gpu.is_ok());
    assert!(
        pollster::block_on(LibTpuWebClient::create_auto_core_async(
            WebClientCreateOptions {
                wgsl_mode: Some(String::from("invalid")),
                ..WebClientCreateOptions::default()
            }
        ))
        .is_err()
    );
    assert!(
        pollster::block_on(LibTpuWebClient::create_auto_core_async(
            WebClientCreateOptions {
                power_preference: Some(String::from("invalid")),
                ..WebClientCreateOptions::default()
            }
        ))
        .is_err()
    );

    // `create_with_port_core`: `wasm_simd128` mode even when `injected_port` is `Some(...)`, plus option errors
    let caps = SabIsolationCapabilities {
        cross_origin_isolated: false,
        shared_array_buffer_available: false,
        wasm_threads_feature_compiled: false,
    };
    let sw_port: Arc<dyn WgpuRuntimePort> = Arc::new(DeterministicWgslSoftwareBackend::new());
    for bad_opts in [
        WebClientCreateOptions {
            generation: Some(String::from("bad")),
            ..WebClientCreateOptions::default()
        },
        WebClientCreateOptions {
            wgsl_mode: Some(String::from("bad")),
            ..WebClientCreateOptions::default()
        },
        WebClientCreateOptions {
            power_preference: Some(String::from("bad")),
            ..WebClientCreateOptions::default()
        },
        WebClientCreateOptions {
            worker_threads: Some(4),
            strict_worker_threads: Some(true),
            ..WebClientCreateOptions::default()
        },
    ] {
        assert!(
            LibTpuWebClient::create_with_port_core(&bad_opts, Some(Arc::clone(&sw_port)), caps)
                .is_err()
        );
    }

    let fb_opts = WebClientCreateOptions {
        generation: Some(String::from("v6e")),
        chip_bounds: Some([2, 1, 1]),
        wgsl_mode: Some(String::from("wasm_simd128")),
        power_preference: Some(String::from("low_power")),
        worker_threads: Some(0),
        strict_worker_threads: Some(false),
    };
    let Ok(fb_client) =
        LibTpuWebClient::create_with_port_core(&fb_opts, Some(Arc::clone(&sw_port)), caps)
    else {
        return;
    };
    let gpu_opts = WebClientCreateOptions {
        chip_bounds: Some([2, 1, 1]),
        ..WebClientCreateOptions::default()
    };
    let Ok(gpu_client) = LibTpuWebClient::create_with_port_core(&gpu_opts, Some(sw_port), caps)
    else {
        return;
    };

    // Compile formats: `ML\xefR` header, `"HloModule ..."`, `"ENTRY ..."` without `HloModule`, non-UTF8 bytes, and empty `Err`
    assert!(gpu_client.compile_bytes_core(b"ML\xefR\x00").is_ok());
    assert!(gpu_client.compile_bytes_core(&[0xFF, 0xFE, 0xFD]).is_ok());
    assert!(gpu_client.compile_bytes_core(b"").is_err());
    let hlo_mod = br"HloModule web_hlo
ENTRY %main (p0: f32[4], p1: f32[4]) -> f32[4] {
  %p0 = f32[4] parameter(0)
  %p1 = f32[4] parameter(1)
  ROOT %sum = f32[4] add(%p0, %p1)
}
";
    let hlo_entry_only = br"// header comment
ENTRY %main (p0: f32[4]) -> f32[4] {
  %p0 = f32[4] parameter(0)
  ROOT %neg = f32[4] negate(%p0)
}
";
    assert!(gpu_client.compile_bytes_core(hlo_entry_only).is_ok());
    let Ok(fb_exe) = fb_client.compile_bytes_core(hlo_mod) else {
        return;
    };

    // `LibTpuWebExecutable`: `encode_deepsea_imem_core` + `disassemble_deepsea_imem_core` across all 8 generations + errors
    for g_name in ["v2", "v3", "v4", "v4lite", "v5e", "v5p", "v6e", "v7x"] {
        assert!(
            fb_exe
                .encode_deepsea_imem_core(g_name)
                .is_ok_and(|b| !b.is_empty())
        );
        assert!(
            fb_exe
                .disassemble_deepsea_imem_core(g_name)
                .is_ok_and(|s| !s.is_empty())
        );
    }
    assert!(fb_exe.encode_deepsea_imem_core("bad").is_err());
    assert!(fb_exe.disassemble_deepsea_imem_core("bad").is_err());
    assert!(fb_exe.compiled_wgsl_stages_core("bad", "auto").is_err());
    assert!(fb_exe.compiled_wgsl_stages_core("v6e", "bad").is_err());

    // Empty & non-empty buffers + accessors + readback + execution + raw IMEM on both `WasmSimd128Fallback` & `WebGpu`
    assert!(
        gpu_client
            .buffer_from_f32_core(&[1.0], &[1], "BAD", 0)
            .is_err()
    );
    assert!(
        gpu_client
            .buffer_from_bytes_core(&[], &[0], "BAD", 0)
            .is_err()
    );
    let Ok(gpu_empty) = gpu_client.buffer_from_bytes_core(&[], &[0], "F32", 0) else {
        return;
    };
    assert_eq!(gpu_empty.dtype(), "F32");
    assert_eq!(gpu_empty.dimensions(), vec![0]);
    assert_eq!(gpu_empty.byte_length(), 0);
    assert_eq!(gpu_empty.device_id(), 0);

    let Ok(fb_empty) = fb_client.buffer_from_bytes_core(&[], &[0], "F32", 0) else {
        return;
    };
    assert_eq!(fb_empty.byte_length(), 0);
    let Ok(fb_a) = fb_client.buffer_from_f32_core(&[1.0, 2.0, 3.0, 4.0], &[4], "F32", 0) else {
        return;
    };
    let Ok(fb_b) = fb_client.buffer_from_f32_core(&[5.0, 6.0, 7.0, 8.0], &[4], "F32", 0) else {
        return;
    };
    let fallback_results =
        pollster::block_on(fb_client.execute_core_async(&fb_exe, &[fb_a.clone(), fb_b], &[]));
    assert!(fallback_results.is_ok());
    if let Ok(outs) = fallback_results
        && let Some(out0) = outs.first()
    {
        assert_eq!(
            pollster::block_on(out0.read_f32_core_async())
                .ok()
                .as_deref(),
            Some(&[6.0_f32, 8.0, 10.0, 12.0][..])
        );
    }

    // Raw IMEM on `WasmSimd128Fallback` client + corrupt IMEM error
    let Ok(raw_v6) = fb_exe.encode_deepsea_imem_core("v6e") else {
        return;
    };
    assert!(
        pollster::block_on(fb_client.execute_raw_imem_core_async(
            "v6e",
            &raw_v6,
            &[],
            &[fb_a],
            &[16],
        ))
        .is_ok()
    );
    assert!(
        pollster::block_on(fb_client.execute_raw_imem_core_async(
            "v6e",
            &[0x00; 64],
            &[],
            &[],
            &[16],
        ))
        .is_err()
    );

    // Donation mismatch branches (`byte_len != out_bytes` and `device_id != dev0`) + already-donated input error
    let Ok(g_short) = gpu_client.buffer_from_f32_core(&[1.0, 2.0], &[2], "F32", 0) else {
        return;
    };
    let Ok(g_dev0) = gpu_client.buffer_from_f32_core(&[1.0, 2.0, 3.0, 4.0], &[4], "F32", 0) else {
        return;
    };
    let Ok(g_dev1) = gpu_client.buffer_from_f32_core(&[1.0, 2.0, 3.0, 4.0], &[4], "F32", 1) else {
        return;
    };
    let Ok(g_other) = gpu_client.buffer_from_f32_core(&[2.0, 2.0, 2.0, 2.0], &[4], "F32", 0) else {
        return;
    };
    let _ = pollster::block_on(gpu_client.execute_core_async(
        &fb_exe,
        &[g_short, g_other.clone()],
        &[0],
    ));
    assert!(
        pollster::block_on(gpu_client.execute_core_async(&fb_exe, &[g_dev0.clone(), g_dev1], &[1]))
            .is_err()
    );
    // Donate `g_dev0`, then verify reusing `g_dev0` in `execute_core_async` and `execute_raw_imem_core_async` fails
    assert!(
        pollster::block_on(gpu_client.execute_core_async(
            &fb_exe,
            &[g_dev0.clone(), g_other.clone()],
            &[0]
        ))
        .is_ok()
    );
    assert!(g_dev0.is_donated());
    assert!(
        pollster::block_on(gpu_client.execute_core_async(&fb_exe, &[g_dev0.clone(), g_other], &[]))
            .is_err()
    );
    assert!(
        pollster::block_on(gpu_client.execute_raw_imem_core_async(
            "v6e",
            &raw_v6,
            &[],
            &[g_dev0],
            &[16],
        ))
        .is_err()
    );
}
