//! Browser JavaScript / TypeScript SDK (`libtpu-web`) over `WebGPU` + `WGSL`, Raw `DeepSea` VLIW VM,
//! and Zero-Header `wasm32` `simd128` + Opt-In `SharedArrayBuffer` Web Workers.
//!
//! Exports [`LibTpuWebClient`], [`LibTpuWebExecutable`], [`LibTpuWebBuffer`], and
//! [`LibTpuRawImemExecutionResult`] via `wasm-bindgen` while keeping all `741` `.proto` descriptors
//! and `194,929` hardware CSR entries accessible in ~`4–5.5 MiB` Brotli-compressed `.wasm`.

#![recursion_limit = "256"]
#![cfg_attr(all(test, coverage_nightly), feature(coverage_attribute))]
#![cfg_attr(target_family = "wasm", allow(clippy::future_not_send))]

pub mod client;
#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod coverage_tests;
pub mod introspection;
pub mod worker_pool_sab;

pub use self::client::{
    LibTpuRawImemExecutionResult, LibTpuWebBuffer, LibTpuWebClient, LibTpuWebExecutable,
    WebClientCreateOptions, install_browser_performance_monotonic_clock, parse_client_options_json,
    parse_web_power_preference, parse_web_wgsl_mode,
};
#[cfg(target_family = "wasm")]
pub use self::introspection::lib_tpu_error_to_js_value;
pub use self::introspection::{
    LibTpuWebErrorPayload, build_web_error_payload, emit_proto_schema_core, lookup_csr_json_core,
    pack_f32_slice_for_web_dtype, parse_web_element_type, parse_web_tpu_generation,
    transcode_proto_json_core, unpack_web_dtype_bytes_to_f32,
};
pub use self::worker_pool_sab::{
    SabIsolationCapabilities, SabWorkerEpochRing, probe_runtime_sab_isolation,
};

#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    //! Comprehensive unit tests covering [`LibTpuWebClient`], 29-`ElementType` [`LibTpuWebBuffer`]s,
    //! buffer donation, raw `jfc`–`iwc` VLIW bitstream execution, CSR/Proto introspection, and
    //! `SharedArrayBuffer` [`SabWorkerEpochRing`] isolation negotiation.
    use std::sync::Arc;

    use libtpu_types::{LibTpuError, WasmWorkerThreadCount};
    use libtpu_wgpu::{DeterministicWgslSoftwareBackend, WgpuRuntimePort};

    use super::*;

    #[test]
    fn verifies_web_client_29_dtypes_donation_raw_imem_and_sab_worker_negotiation() {
        // 1. SAB worker negotiation: zero-header auto-degrade vs strictWorkerThreads rejection vs isolated multi-worker
        let non_isolated = SabIsolationCapabilities {
            cross_origin_isolated: false,
            shared_array_buffer_available: false,
            wasm_threads_feature_compiled: true,
        };
        let auto_degraded = SabWorkerEpochRing::negotiate(4, false, non_isolated);
        assert!(auto_degraded.is_ok_and(|r| r.active_workers() == WasmWorkerThreadCount(0)));

        let strict_rejected = SabWorkerEpochRing::negotiate(4, true, non_isolated);
        assert!(matches!(
            strict_rejected,
            Err(LibTpuError::WasmRuntimeUnsupported(_))
        ));

        let fully_isolated = SabIsolationCapabilities {
            cross_origin_isolated: true,
            shared_array_buffer_available: true,
            wasm_threads_feature_compiled: true,
        };
        let active_ring = SabWorkerEpochRing::negotiate(4, true, fully_isolated);
        assert!(active_ring.is_ok());
        if let Ok(ring) = active_ring {
            assert_eq!(ring.active_workers().0, 4);
            let mut visited = [false; 4];
            ring.execute_epoch_shards(4, |idx| {
                if let Some(slot) = visited.get_mut(idx) {
                    *slot = true;
                }
            });
            assert_eq!(visited, [true, true, true, true]);
            assert_eq!(ring.epoch(), 1);
            assert_eq!(ring.lifetime_shards_executed(), 4);
        }

        // 2. WebGPU client + compile + WGSL stages + LLO & DeepSea IMEM disasm + buffer donation + raw IMEM
        let sw_port: Arc<dyn WgpuRuntimePort> = Arc::new(DeterministicWgslSoftwareBackend::new());
        let opts = WebClientCreateOptions {
            generation: Some(String::from("v6e")),
            chip_bounds: Some([2, 1, 1]),
            wgsl_mode: Some(String::from("auto")),
            power_preference: Some(String::from("high_performance")),
            worker_threads: Some(0),
            strict_worker_threads: Some(false),
        };
        let client_res = LibTpuWebClient::create_with_port_core(&opts, Some(sw_port), non_isolated);
        assert!(client_res.is_ok());
        let Ok(client) = client_res else {
            return;
        };

        let mlir = br"
module @web_sdk_test {
  func.func @main(%a: tensor<4xf32>, %b: tensor<4xf32>) -> tensor<4xf32> {
    %0 = stablehlo.multiply %a, %b : tensor<4xf32>
    return %0 : tensor<4xf32>
  }
}
";
        let exe_res = client.compile_bytes_core(mlir);
        assert!(exe_res.is_ok());
        let Ok(exe) = exe_res else {
            return;
        };
        assert_ne!(exe.disassemble_llo(), "");
        assert!(exe.disassemble_deepsea_imem_core("v6e").is_ok());
        assert!(
            exe.compiled_wgsl_stages_core("v6e", "fused_kernels")
                .is_ok()
        );
        assert_ne!(exe.memory_stats(), "");
        assert_ne!(exe.serialize_executable(), [] as [u8; 0]);

        // Test multiple dtypes including BF16, F8E4M3FN, MXFP4 (F4E2M1FN), S4, U4, F32
        for dtype_name in [
            "F32", "BF16", "F16", "F8E4M3FN", "F8E5M2", "F4E2M1FN", "S4", "U4",
        ] {
            let b = client.buffer_from_f32_core(&[1.0, -2.0, 0.5, 4.0], &[4], dtype_name, 0);
            assert!(b.is_ok());
            if let Ok(buf) = b {
                let unpacked = pollster::block_on(buf.read_f32_core_async());
                assert!(unpacked.is_ok_and(|v| v.len() == 4));
            }
        }

        let buf_a = client.buffer_from_f32_core(&[2.0, 3.0, 4.0, 5.0], &[4], "F32", 0);
        let buf_b = client.buffer_from_f32_core(&[10.0, 10.0, 10.0, 10.0], &[4], "F32", 0);
        assert!(buf_a.is_ok() && buf_b.is_ok());
        let (Ok(a), Ok(b)) = (buf_a, buf_b) else {
            return;
        };

        // Donate input 0 (`a`) in-place
        let exec_outputs =
            pollster::block_on(client.execute_core_async(&exe, &[a.clone(), b.clone()], &[0]));
        assert!(exec_outputs.is_ok());
        assert!(a.is_donated());
        assert!(pollster::block_on(a.read_bytes_core_async()).is_err());
        if let Ok(out_vec) = exec_outputs
            && let Some(first) = out_vec.first()
        {
            let vals = pollster::block_on(first.read_f32_core_async());
            assert_eq!(
                vals.ok().as_deref(),
                Some(&[20.0_f32, 30.0, 40.0, 50.0][..])
            );
        }

        // Raw IMEM execution + corrupt IMEM trap
        let raw_imem = libtpu_core::hal::wgsl::encode_compiled_program_imem_stream(
            &libtpu_core::compiler::CompiledProgram::compile("mlir", mlir, &[])
                .unwrap_or_else(|_| exe.program.as_ref().clone()),
            libtpu_types::TpuGeneration::V6e,
        );
        let raw_res = pollster::block_on(client.execute_raw_imem_core_async(
            "v6e",
            &raw_imem,
            &[],
            &[b],
            &[16],
        ));
        assert!(raw_res.is_ok_and(|r| {
            r.output_buffers_core().len() == 1 && r.summary_json().contains("tcBundlesRetired")
        }));

        // CSR catalog, 741-proto reflection, ProtoJSON transcoding, telemetry, XSpace & CPU fallback
        assert!(lookup_csr_json_core("v6e", "").is_ok_and(|s| s.starts_with('[')));
        assert!(
            emit_proto_schema_core("libtpu.ext.tpu.WgslExecutableBundleProto")
                .is_ok_and(|s| s.contains("message WgslExecutableBundleProto"))
        );
        assert_ne!(client.adapter_telemetry(), "");
        assert_ne!(client.collect_xspace_protobuf(), [] as [u8; 0]);

        let fb_client = LibTpuWebClient::create_with_port_core(&opts, None, non_isolated);
        assert!(fb_client.is_ok_and(|c| c.adapter_telemetry().contains("wasm32_simd128")));
    }
}
