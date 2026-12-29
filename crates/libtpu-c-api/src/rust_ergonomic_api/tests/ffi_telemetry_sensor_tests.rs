//! Unit tests for `libtpu_rs_*` Typed FFI, CSR lookup, `BarnaCore`, telemetry, and sensors.
#![allow(clippy::too_many_lines)]

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

#[test]
#[allow(clippy::too_many_lines)]
fn test_libtpu_rs_ffi_telemetry_megascale_and_sensors() {
    let in0: Vec<u8> = [2.0_f32, 4.0, 6.0, 8.0]
        .into_iter()
        .flat_map(f32::to_le_bytes)
        .collect();
    let in1: Vec<u8> = [1.0_f32, 2.0, 3.0, 4.0]
        .into_iter()
        .flat_map(f32::to_le_bytes)
        .collect();
    // SAFETY: Exercising ergonomic FFI, telemetry, and sensor C ABI contracts.
    unsafe {
        // Test libtpu_rs_register_ffi_handler & libtpu_rs_inspect_register_allocation
        assert_eq!(
            libtpu_rs_inspect_register_allocation(ptr::null(), ptr::null_mut(), 0),
            0
        );
        assert_eq!(
            libtpu_rs_executable_buffer_assignment_proto(ptr::null(), ptr::null_mut(), 0),
            0
        );
        libtpu_rs_status_free(libtpu_rs_register_ffi_handler(
            ptr::null(),
            Some(test_xla_ffi_ok_handler),
        ));
        libtpu_rs_status_free(libtpu_rs_register_ffi_handler(c"ffi_null".as_ptr(), None));
        assert_eq!(
            libtpu_rs_register_ffi_handler(
                c"rs_ffi_double".as_ptr(),
                Some(test_xla_ffi_ok_handler),
            )
            .code,
            0
        );
        let ffi_in = ElementType::F32.pack_from_f64_slice(&[1.0, 2.0, 3.0, 4.0]);
        let ffi_attrs = libtpu_core::compiler::InstructionAttrs {
            output_shape: Some(libtpu_core::types::Shape {
                element_type: ElementType::F32,
                dims: vec![4],
                dynamic_dims: vec![false],
                layout: libtpu_core::types::MemoryLayout::default_tpu_tiled(1),
            }),
            ..libtpu_core::compiler::InstructionAttrs::default()
        };
        let ffi_res =
            libtpu_core::hal::invoke_custom_call_handler("rs_ffi_double", &[&ffi_in], &ffi_attrs);
        assert_eq!(
            ffi_res
                .and_then(Result::ok)
                .map(|b| ElementType::F32.unpack_to_f64_vec(&b)),
            Some(vec![2.0, 4.0, 6.0, 8.0])
        );
        let _ = libtpu_core::hal::unregister_custom_call_handler("rs_ffi_double");

        assert_eq!(
            libtpu_rs_register_ffi_handler(
                c"rs_ffi_fail".as_ptr(),
                Some(test_xla_ffi_err_handler),
            )
            .code,
            0
        );
        assert!(
            libtpu_core::hal::invoke_custom_call_handler("rs_ffi_fail", &[&ffi_in], &ffi_attrs)
                .is_some_and(|r| r.is_err())
        );
        let _ = libtpu_core::hal::unregister_custom_call_handler("rs_ffi_fail");

        let chip_len = libtpu_rs_query_chip_config_summary(ptr::null_mut(), 0);
        assert!(chip_len > 0);
        let mut chip_buf = vec![c_char::default(); chip_len + 1];
        assert_eq!(
            libtpu_rs_query_chip_config_summary(chip_buf.as_mut_ptr(), chip_buf.len()),
            chip_len
        );
        assert_eq!(libtpu_rs_compute_ici_route(0, 0, 0, 3, 0, 0, 1), 1);
        assert_eq!(libtpu_rs_compute_ici_route(0, 0, 0, 3, 0, 0, 0), 3);

        assert_eq!(libtpu_rs_lookup_csr_by_path(ptr::null()), u64::MAX);
        assert_eq!(
            libtpu_rs_lookup_csr_by_path(c"nonexistent.csr.path".as_ptr()),
            u64::MAX
        );
        let csr_off = libtpu_rs_lookup_csr_by_path(c"tc_0.tcs_core_state.RUN_STATUS".as_ptr());
        assert_ne!(csr_off, u64::MAX);
        assert_eq!(
            libtpu_rs_lookup_csr_by_offset(0xDEAD_BEEF_FFFF, ptr::null_mut(), 0),
            0
        );
        let csr_nm_len = libtpu_rs_lookup_csr_by_offset(csr_off, ptr::null_mut(), 0);
        assert!(csr_nm_len > 0);
        let mut csr_nm_buf = vec![c_char::default(); csr_nm_len + 1];
        assert_eq!(
            libtpu_rs_lookup_csr_by_offset(csr_off, csr_nm_buf.as_mut_ptr(), csr_nm_buf.len()),
            csr_nm_len
        );

        let mut bc_client: *mut PJRT_Client = ptr::null_mut();
        let _ = libtpu_rs_client_create(ptr::addr_of_mut!(bc_client));
        let mut bc_exec: *mut PJRT_LoadedExecutable = ptr::null_mut();
        libtpu_rs_status_free(libtpu_rs_compile_standard_mlir_bytecode(
            ptr::null_mut(),
            c"module @m { stablehlo.add }".as_ptr(),
            ptr::addr_of_mut!(bc_exec),
        ));
        libtpu_rs_status_free(libtpu_rs_compile_standard_mlir_bytecode(
            bc_client,
            c"".as_ptr(),
            ptr::addr_of_mut!(bc_exec),
        ));
        assert_eq!(
            libtpu_rs_compile_standard_mlir_bytecode(
                bc_client,
                c"module @m { func.func @main(%a: tensor<4xf32>, %b: tensor<4xf32>) -> tensor<4xf32> { %0 = stablehlo.add %a, %b : tensor<4xf32> func.return %0 : tensor<4xf32> } }".as_ptr(),
                ptr::addr_of_mut!(bc_exec),
            )
            .code,
            0
        );
        libtpu_rs_executable_destroy(bc_exec);
        libtpu_rs_client_destroy(bc_client);

        let grpc_c = libtpu_rs_coordinator_create();
        let empty_grpc_frame = [0_u8; 5];
        assert_eq!(
            libtpu_rs_coordinator_invoke_grpc_method(
                ptr::null(),
                c"RegisterTask".as_ptr(),
                empty_grpc_frame.as_ptr(),
                5,
                ptr::null_mut(),
                0
            ),
            0
        );
        assert_eq!(
            libtpu_rs_coordinator_invoke_grpc_method(
                grpc_c,
                c"Unknown".as_ptr(),
                empty_grpc_frame.as_ptr(),
                5,
                ptr::null_mut(),
                0
            ),
            0
        );
        let g_len = libtpu_rs_coordinator_invoke_grpc_method(
            grpc_c,
            c"/tensorflow.CoordinationService/RegisterTask".as_ptr(),
            empty_grpc_frame.as_ptr(),
            5,
            ptr::null_mut(),
            0,
        );
        assert!(g_len >= 5);
        let mut g_buf = vec![0_u8; g_len];
        assert_eq!(
            libtpu_rs_coordinator_invoke_grpc_method(
                grpc_c,
                c"/tensorflow.CoordinationService/RegisterTask".as_ptr(),
                empty_grpc_frame.as_ptr(),
                5,
                g_buf.as_mut_ptr(),
                0,
            ),
            g_len
        );
        assert_eq!(
            libtpu_rs_coordinator_invoke_grpc_method(
                grpc_c,
                c"/tensorflow.CoordinationService/RegisterTask".as_ptr(),
                empty_grpc_frame.as_ptr(),
                5,
                g_buf.as_mut_ptr(),
                g_buf.len(),
            ),
            g_len
        );
        libtpu_rs_coordinator_destroy(grpc_c);

        assert_eq!(
            libtpu_rs_profiler_collect_tool_data(ptr::null(), ptr::null_mut(), 0),
            0
        );
        let td_len =
            libtpu_rs_profiler_collect_tool_data(c"trace_viewer.json".as_ptr(), ptr::null_mut(), 0);
        assert!(td_len > 0);
        let mut td_buf = vec![0_u8; td_len];
        assert_eq!(
            libtpu_rs_profiler_collect_tool_data(
                c"trace_viewer.json".as_ptr(),
                td_buf.as_mut_ptr(),
                0
            ),
            td_len
        );
        assert_eq!(
            libtpu_rs_profiler_collect_tool_data(
                c"trace_viewer.json".as_ptr(),
                td_buf.as_mut_ptr(),
                td_buf.len()
            ),
            td_len
        );

        libtpu_rs_status_free(libtpu_rs_verify_all_293_protodesc_catalog(ptr::null_mut()));
        let mut cat_cnt: usize = 0;
        assert_eq!(
            libtpu_rs_verify_all_293_protodesc_catalog(ptr::addr_of_mut!(cat_cnt)).code,
            0
        );
        assert_eq!(cat_cnt, 739);

        libtpu_rs_status_free(libtpu_rs_multicore_vm_execute(
            ptr::null(),
            ptr::null(),
            0,
            ptr::null(),
            0,
            ptr::null_mut(),
            0,
            ptr::null_mut(),
        ));
        let mut mc_client: *mut PJRT_Client = ptr::null_mut();
        let _ = libtpu_rs_client_create(ptr::addr_of_mut!(mc_client));
        let mut mc_exec: *mut PJRT_LoadedExecutable = ptr::null_mut();
        let mc_code = b"module @mc { stablehlo.add }";
        let _ = libtpu_rs_compile(
            mc_client,
            c"mlir".as_ptr(),
            mc_code.as_ptr(),
            mc_code.len(),
            ptr::addr_of_mut!(mc_exec),
        );
        let mut mc_out0 = [0_u8; 16];
        let mut mc_lookups: u64 = 0;
        assert_eq!(
            libtpu_rs_multicore_vm_execute(
                mc_exec,
                in0.as_ptr(),
                in0.len(),
                in1.as_ptr(),
                in1.len(),
                mc_out0.as_mut_ptr(),
                mc_out0.len(),
                ptr::null_mut(),
            )
            .code,
            0
        );
        assert_eq!(
            libtpu_rs_multicore_vm_execute(
                mc_exec,
                in0.as_ptr(),
                in0.len(),
                in1.as_ptr(),
                in1.len(),
                mc_out0.as_mut_ptr(),
                mc_out0.len(),
                ptr::addr_of_mut!(mc_lookups),
            )
            .code,
            0
        );
        libtpu_rs_executable_destroy(mc_exec);
        libtpu_rs_client_destroy(mc_client);

        libtpu_rs_status_free(libtpu_assemble_llo_vliw(
            ptr::null(),
            ptr::null_mut(),
            0,
            ptr::null_mut(),
        ));
        let mut asm_len: usize = 0;
        libtpu_rs_status_free(libtpu_assemble_llo_vliw(
            c"invalid_llo_line".as_ptr(),
            ptr::null_mut(),
            0,
            ptr::addr_of_mut!(asm_len),
        ));
        let valid_llo = c"[pc=0000 gen=v5 stall=0] { S0(op=1, $s0 <- $s0, $s0, imm=0) | V0(AddF32, $v0 <- $v0, $v1, $v0) }";
        assert_eq!(
            libtpu_assemble_llo_vliw(
                valid_llo.as_ptr(),
                ptr::null_mut(),
                0,
                ptr::addr_of_mut!(asm_len),
            )
            .code,
            0
        );
        assert_eq!(asm_len, 64);
        let mut asm_bytes = [0_u8; 64];
        assert_eq!(
            libtpu_assemble_llo_vliw(
                valid_llo.as_ptr(),
                asm_bytes.as_mut_ptr(),
                asm_bytes.len(),
                ptr::addr_of_mut!(asm_len),
            )
            .code,
            0
        );
        assert_eq!(
            libtpu_disassemble_llo_vliw(ptr::null(), 0, ptr::null_mut(), 0),
            0
        );
        let dis_len =
            libtpu_disassemble_llo_vliw(asm_bytes.as_ptr(), asm_bytes.len(), ptr::null_mut(), 0);
        assert!(dis_len > 0);
        let mut dis_buf = vec![c_char::default(); dis_len + 1];
        assert_eq!(
            libtpu_disassemble_llo_vliw(
                asm_bytes.as_ptr(),
                asm_bytes.len(),
                dis_buf.as_mut_ptr(),
                dis_buf.len(),
            ),
            dis_len
        );

        libtpu_rs_status_free(libtpu_rs_profiler_record_hardware_step(
            ptr::null_mut(),
            1,
            1,
            1,
            1,
            1,
        ));
        let mut c_prof: *mut crate::tpu_driver_types::TpuProfiler = ptr::null_mut();
        crate::legacy_tf_api::TpuProfiler_Create(ptr::addr_of_mut!(c_prof), ptr::null_mut());
        assert_eq!(
            libtpu_rs_profiler_record_hardware_step(c_prof, 8, 2048, 1024, 512, 2).code,
            0
        );
        crate::legacy_tf_api::TpuProfiler_Destroy(c_prof);

        let mut ack_sync: u64 = 0;
        libtpu_rs_status_free(libtpu_rs_service_host_command(
            ptr::null(),
            0,
            ptr::addr_of_mut!(ack_sync),
        ));
        let bad_env = [0xFF_u8, 0xFF, 0xFF];
        libtpu_rs_status_free(libtpu_rs_service_host_command(
            bad_env.as_ptr(),
            bad_env.len(),
            ptr::null_mut(),
        ));
        libtpu_rs_status_free(libtpu_rs_service_host_command(
            bad_env.as_ptr(),
            bad_env.len(),
            ptr::addr_of_mut!(ack_sync),
        ));
        for op in [1_i32, 2, 3, 4, 8, 99] {
            let valid_env = libtpu_core::proto::HostCommandEnvelopeProto {
                opcode: op,
                continuation_id: 10,
                core_id: 0,
                handler_id: 2,
                payload: b"pkt".to_vec(),
                ..libtpu_core::proto::HostCommandEnvelopeProto::default()
            }
            .encode();
            assert_eq!(
                libtpu_rs_service_host_command(
                    valid_env.as_ptr(),
                    valid_env.len(),
                    ptr::addr_of_mut!(ack_sync),
                )
                .code,
                0
            );
        }

        assert_eq!(
            libtpu_rs_query_rematerialization_report(ptr::null(), 256, ptr::null_mut(), 0),
            0
        );
        let mut rem_client: *mut PJRT_Client = ptr::null_mut();
        let _ = libtpu_rs_client_create(ptr::addr_of_mut!(rem_client));
        let mut rem_exec: *mut PJRT_LoadedExecutable = ptr::null_mut();
        let rem_code = b"module @rem { stablehlo.add }";
        let _ = libtpu_rs_compile(
            rem_client,
            c"mlir".as_ptr(),
            rem_code.as_ptr(),
            rem_code.len(),
            ptr::addr_of_mut!(rem_exec),
        );
        let rem_len = libtpu_rs_query_rematerialization_report(rem_exec, 256, ptr::null_mut(), 0);
        assert!(rem_len > 0);
        let mut rem_buf = vec![c_char::default(); rem_len + 1];
        assert_eq!(
            libtpu_rs_query_rematerialization_report(
                rem_exec,
                256,
                rem_buf.as_mut_ptr(),
                rem_buf.len()
            ),
            rem_len
        );
        libtpu_rs_status_free(libtpu_rs_execute_barnacore_program(
            ptr::null(),
            1,
            ptr::null_mut(),
        ));
        let mut sc_ops: u64 = 0;
        assert_eq!(
            libtpu_rs_execute_barnacore_program(rem_exec, 1, ptr::addr_of_mut!(sc_ops)).code,
            0
        );
        assert!(sc_ops >= 1);
        assert!(!libtpu_rs_runtime_sync_vtable().is_null());
        libtpu_rs_status_free(libtpu_rs_query_phase5_telemetry(ptr::null_mut()));
        let mut p5_snap = LibTpuPhase5Telemetry::default();
        assert_eq!(
            libtpu_rs_query_phase5_telemetry(ptr::addr_of_mut!(p5_snap)).code,
            0
        );
        libtpu_rs_status_free(libtpu_rs_query_graduation_telemetry(ptr::null_mut()));
        let mut grad_snap = LibTpuGraduationTelemetry::default();
        assert_eq!(
            libtpu_rs_query_graduation_telemetry(ptr::addr_of_mut!(grad_snap)).code,
            0
        );
        assert!(grad_snap.numa_gemm_workers >= 1);
        libtpu_rs_status_free(libtpu_rs_query_silicon_frontier_telemetry(ptr::null_mut()));
        let mut frontier_snap = LibTpuSiliconFrontierTelemetry::default();
        assert_eq!(
            libtpu_rs_query_silicon_frontier_telemetry(ptr::addr_of_mut!(frontier_snap)).code,
            0
        );
        libtpu_rs_status_free(libtpu_rs_get_pmu_telemetry_snapshot(0, ptr::null_mut()));
        let mut pmu_snap = LibTpuPmuTelemetrySnapshot::default();
        libtpu_rs_status_free(libtpu_rs_get_pmu_telemetry_snapshot(
            64,
            ptr::addr_of_mut!(pmu_snap),
        ));
        assert_eq!(
            libtpu_rs_get_pmu_telemetry_snapshot(0, ptr::addr_of_mut!(pmu_snap)).code,
            0
        );
        assert!(pmu_snap.total_step_cycles >= 1_000);
        libtpu_rs_status_free(libtpu_rs_get_vfio_bar2_stats(ptr::null_mut()));
        let mut bar2_stats = LibTpuVfioBar2PinningStats::default();
        assert_eq!(
            libtpu_rs_get_vfio_bar2_stats(ptr::addr_of_mut!(bar2_stats)).code,
            0
        );
        assert!(libtpu_rs_buffer_is_deleted(ptr::null()));
        let compiler_lock = crate::TEST_GLOBAL_COMPILER_LOCK.lock();
        let bad_lvl = libtpu_rs_set_autotune_level(99);
        assert_ne!(bad_lvl.code, 0);
        libtpu_rs_status_free(bad_lvl);
        assert_eq!(libtpu_rs_set_autotune_level(2).code, 0);
        assert_eq!(libtpu_rs_get_autotune_level(), 2);
        assert_eq!(libtpu_rs_set_autotune_level(0).code, 0);
        assert_eq!(libtpu_rs_get_autotune_level(), 0);
        drop(compiler_lock);

        // 0.0.54 MegascaleErrorDigestEvent C11 FFI verification
        libtpu_rs_status_free(libtpu_rs_build_megascale_error_digest_test_event(
            false,
            ptr::null_mut(),
            0,
            ptr::null_mut(),
        ));
        let mut digest_len: usize = 0;
        libtpu_rs_status_free(libtpu_rs_build_megascale_error_digest_test_event(
            false,
            ptr::null_mut(),
            0,
            ptr::addr_of_mut!(digest_len),
        ));
        assert!(digest_len > 0);
        let mut digest_buf = vec![0_u8; digest_len];
        assert_eq!(
            libtpu_rs_build_megascale_error_digest_test_event(
                false,
                digest_buf.as_mut_ptr(),
                digest_buf.len(),
                ptr::addr_of_mut!(digest_len),
            )
            .code,
            0
        );
        libtpu_rs_status_free(libtpu_rs_inspect_megascale_error_digest(
            1,
            digest_buf.as_ptr(),
            digest_len,
            ptr::null_mut(),
        ));
        let mut sum = LibTpuMegascaleErrorDigestSummary::default();
        libtpu_rs_status_free(libtpu_rs_inspect_megascale_error_digest(
            1,
            ptr::null(),
            4,
            ptr::addr_of_mut!(sum),
        ));
        libtpu_rs_status_free(libtpu_rs_inspect_megascale_error_digest(
            1,
            ptr::null(),
            0,
            ptr::addr_of_mut!(sum),
        ));
        assert_eq!(
            libtpu_rs_inspect_megascale_error_digest(
                1,
                digest_buf.as_ptr(),
                digest_len,
                ptr::addr_of_mut!(sum),
            )
            .code,
            0
        );
        assert_eq!(sum.culprit_worker_count, 1);
        assert_eq!(sum.faulty_link_count, 1);
        assert_eq!(sum.worker_error_count, 1);
        assert_eq!(sum.primary_culprit_chip_id, 1);
        let mut sparse_len: usize = 0;
        let mut sparse_buf = vec![0_u8; 512];
        assert_eq!(
            libtpu_rs_build_megascale_error_digest_test_event(
                true,
                sparse_buf.as_mut_ptr(),
                sparse_buf.len(),
                ptr::addr_of_mut!(sparse_len),
            )
            .code,
            0
        );
        assert_eq!(
            libtpu_rs_inspect_megascale_error_digest(
                2,
                sparse_buf.as_ptr(),
                sparse_len,
                ptr::addr_of_mut!(sum),
            )
            .code,
            0
        );
        assert_eq!(sum.culprit_worker_count, 0);
        libtpu_rs_status_free(libtpu_rs_build_megascale_error_digest_test_event(
            false,
            ptr::null_mut(),
            512,
            ptr::addr_of_mut!(sparse_len),
        ));
        libtpu_rs_status_free(libtpu_rs_build_megascale_error_digest_test_event(
            false,
            sparse_buf.as_mut_ptr(),
            1,
            ptr::addr_of_mut!(sparse_len),
        ));
        let meta_only_bytes = libtpu_core::proto::ProtoSchemaMessage::encode_proto(
            &libtpu_core::proto::MegascaleErrorDigestEventProto {
                metadata: Some(libtpu_core::proto::MegascaleErrorDigestEventMetadataProto {
                    first_error_type: String::from("META_ONLY"),
                }),
                payload: None,
            },
        );
        assert_eq!(
            libtpu_rs_inspect_megascale_error_digest(
                3,
                meta_only_bytes.as_ptr(),
                meta_only_bytes.len(),
                ptr::addr_of_mut!(sum),
            )
            .code,
            0
        );
        let payload_bare_bytes =
            libtpu_core::proto::ProtoSchemaMessage::encode_proto(
                &libtpu_core::proto::MegascaleErrorDigestEventProto {
                    metadata: None,
                    payload: Some(
                        libtpu_core::proto::MegascaleErrorDigestEventPayloadProto {
                            potential_culprit_workers: vec![
                                libtpu_core::proto::MegascaleWorkerInfoProto::default(),
                            ],
                            faulty_network_links: vec![
                                libtpu_core::proto::megascale_error_digest_event_payload::NetworkLink::default(),
                            ],
                            ..libtpu_core::proto::MegascaleErrorDigestEventPayloadProto::default()
                        },
                    ),
                },
            );
        assert_eq!(
            libtpu_rs_inspect_megascale_error_digest(
                4,
                payload_bare_bytes.as_ptr(),
                payload_bare_bytes.len(),
                ptr::addr_of_mut!(sum),
            )
            .code,
            0
        );

        libtpu_rs_executable_destroy(rem_exec);
        libtpu_rs_client_destroy(rem_client);

        assert_eq!(crate::VERSION, "0.0.55");
        assert_eq!(crate::VERSION, env!("CARGO_PKG_VERSION"));
        assert_eq!(
            CStr::from_ptr(libtpu_rs_version()).to_str(),
            Ok(libtpu_core::LIBTPU_PYPI_VERSION)
        );
        let showcase_summary = run_pjrt_v0120_showcase().unwrap_or_default();
        assert!(showcase_summary.contains("libtpu=0.0.55 pjrt=v0.120 (1144B)"));
        assert!(showcase_summary.contains("out=[2.0, 6.0, 12.0, 20.0]"));
        assert_eq!(
            run_pjrt_v0119_showcase().unwrap_or_default(),
            showcase_summary
        );
        assert!(run_pjrt_v0120_showcase_with_program("").is_err());
        assert!(run_pjrt_v0119_showcase_with_program("").is_err());

        // Cover `libtpu_rs_buffer_is_deleted` non-null branch and `libtpu_rs_execute_with_options`
        // zero-input and non-donatable index branches:
        let mut opt_client: *mut PJRT_Client = ptr::null_mut();
        assert_eq!(
            libtpu_rs_client_create(ptr::addr_of_mut!(opt_client)).code,
            0
        );
        let host_f32 = [1.0_f32];
        let dims_1 = [1_i64];
        let mut live_buf: *mut PJRT_Buffer = ptr::null_mut();
        assert_eq!(
            libtpu_rs_buffer_from_host(
                opt_client,
                0,
                11,
                dims_1.as_ptr(),
                1,
                host_f32.as_ptr().cast(),
                4,
                ptr::addr_of_mut!(live_buf),
            )
            .code,
            0
        );
        assert!(!libtpu_rs_buffer_is_deleted(live_buf));

        let zero_arg_mlir = b"module { func.func @main() -> tensor<1xf32> { %c = stablehlo.constant dense<[7.0]> : tensor<1xf32> return %c : tensor<1xf32> } }";
        let mut zero_exec: *mut PJRT_LoadedExecutable = ptr::null_mut();
        assert_eq!(
            libtpu_rs_compile(
                opt_client,
                c"mlir".as_ptr(),
                zero_arg_mlir.as_ptr(),
                zero_arg_mlir.len(),
                ptr::addr_of_mut!(zero_exec),
            )
            .code,
            0
        );
        let mut zero_out: *mut PJRT_Buffer = ptr::null_mut();
        let non_donatable = [0_i64, -1_i64];
        assert_eq!(
            libtpu_rs_execute_with_options(
                zero_exec,
                0,
                ptr::null(),
                0,
                non_donatable.as_ptr(),
                0,
                ptr::addr_of_mut!(zero_out),
                1,
            )
            .code,
            0
        );
        libtpu_rs_buffer_destroy(zero_out);

        let mut zero_out2: *mut PJRT_Buffer = ptr::null_mut();
        assert_eq!(
            libtpu_rs_execute_with_options(
                zero_exec,
                0,
                ptr::null(),
                0,
                non_donatable.as_ptr(),
                non_donatable.len(),
                ptr::addr_of_mut!(zero_out2),
                1,
            )
            .code,
            0
        );
        libtpu_rs_buffer_destroy(zero_out2);
        let mut zero_out3: *mut PJRT_Buffer = ptr::null_mut();
        let live_inputs = [live_buf.cast_const()];
        assert_eq!(
            libtpu_rs_execute_with_options(
                zero_exec,
                0,
                live_inputs.as_ptr(),
                0,
                non_donatable.as_ptr(),
                0,
                ptr::addr_of_mut!(zero_out3),
                1,
            )
            .code,
            0
        );
        libtpu_rs_buffer_destroy(zero_out3);
        libtpu_rs_executable_destroy(zero_exec);
        libtpu_rs_buffer_destroy(live_buf);

        // Phase 2 §5.2 `libtpu_rs_load_tensor_from_file_p2p` all branches
        let mut p2p_out: *mut PJRT_Buffer = ptr::null_mut();
        let null_st = libtpu_rs_load_tensor_from_file_p2p(
            ptr::null_mut(),
            0,
            11,
            dims_1.as_ptr(),
            1,
            c"/tmp/x".as_ptr(),
            0,
            false,
            ptr::addr_of_mut!(p2p_out),
        );
        assert_ne!(null_st.code, 0);
        libtpu_rs_status_free(null_st);

        let null_dims_st = libtpu_rs_load_tensor_from_file_p2p(
            opt_client,
            0,
            11,
            ptr::null(),
            1,
            c"/tmp/x".as_ptr(),
            0,
            false,
            ptr::addr_of_mut!(p2p_out),
        );
        assert_ne!(null_dims_st.code, 0);
        libtpu_rs_status_free(null_dims_st);

        let bad_type_st = libtpu_rs_load_tensor_from_file_p2p(
            opt_client,
            0,
            999,
            dims_1.as_ptr(),
            1,
            c"/tmp/x".as_ptr(),
            0,
            false,
            ptr::addr_of_mut!(p2p_out),
        );
        assert_ne!(bad_type_st.code, 0);
        libtpu_rs_status_free(bad_type_st);

        let neg_dim = [-1_i64];
        let bad_shape_st = libtpu_rs_load_tensor_from_file_p2p(
            opt_client,
            0,
            11,
            neg_dim.as_ptr(),
            1,
            c"/tmp/x".as_ptr(),
            0,
            false,
            ptr::addr_of_mut!(p2p_out),
        );
        assert_ne!(bad_shape_st.code, 0);
        libtpu_rs_status_free(bad_shape_st);

        let bad_utf8: [u8; 2] = [0xFF, 0x00];
        let utf8_st = libtpu_rs_load_tensor_from_file_p2p(
            opt_client,
            0,
            11,
            ptr::null(),
            0,
            bad_utf8.as_ptr().cast(),
            0,
            false,
            ptr::addr_of_mut!(p2p_out),
        );
        assert_ne!(utf8_st.code, 0);
        libtpu_rs_status_free(utf8_st);

        let ckpt_file =
            std::env::temp_dir().join(format!("libtpu_erg_p2p_{}.safetensors", std::process::id()));
        let _ = std::fs::write(&ckpt_file, 42.5_f32.to_le_bytes());
        let c_ckpt = CString::new(ckpt_file.to_string_lossy().as_bytes()).unwrap_or_default();
        let strict_fail = libtpu_rs_load_tensor_from_file_p2p(
            opt_client,
            0,
            11,
            dims_1.as_ptr(),
            1,
            c_ckpt.as_ptr(),
            0,
            true,
            ptr::addr_of_mut!(p2p_out),
        );
        assert_ne!(strict_fail.code, 0);
        libtpu_rs_status_free(strict_fail);

        let ok_st = libtpu_rs_load_tensor_from_file_p2p(
            opt_client,
            0,
            11,
            dims_1.as_ptr(),
            1,
            c_ckpt.as_ptr(),
            0,
            false,
            ptr::addr_of_mut!(p2p_out),
        );
        assert_eq!(ok_st.code, 0);
        let mut read_f32 = 0.0_f32;
        assert_eq!(
            libtpu_rs_buffer_to_host(p2p_out, ptr::addr_of_mut!(read_f32).cast(), 4).code,
            0
        );
        assert!((read_f32 - 42.5_f32).abs() < 1e-6);
        libtpu_rs_buffer_destroy(p2p_out);
        let _ = std::fs::remove_file(&ckpt_file);

        let null_prov_st = libtpu_rs_query_execution_backend(opt_client, ptr::null_mut());
        assert_ne!(null_prov_st.code, 0);
        libtpu_rs_status_free(null_prov_st);

        let mut prov_code = 0_u8;
        let prov_st = libtpu_rs_query_execution_backend(opt_client, ptr::addr_of_mut!(prov_code));
        assert_eq!(prov_st.code, 0);
        assert!(matches!(prov_code, 1 | 2));

        let mut global_prov_code = 0_u8;
        let global_prov_st =
            libtpu_rs_query_execution_backend(ptr::null(), ptr::addr_of_mut!(global_prov_code));
        assert_eq!(global_prov_st.code, 0);
        assert!(matches!(global_prov_code, 1 | 2));

        let bad_cfg_st = query_execution_backend_with_config(
            Err(LibTpuError::InvalidArgument {
                parameter: "LIBTPU_INIT_ARGS",
                reason: String::from("malformed flag"),
            }),
            ptr::addr_of_mut!(global_prov_code),
        );
        assert_ne!(bad_cfg_st.code, 0);
        libtpu_rs_status_free(bad_cfg_st);

        let mut strict_hw_cfg = libtpu_core::config::TpuInitConfig::default();
        let _ = strict_hw_cfg.apply_init_args("--tpu_driver_mode=hardware");
        let strict_hw_st = query_execution_backend_with_config(
            Ok(strict_hw_cfg),
            ptr::addr_of_mut!(global_prov_code),
        );
        if strict_hw_st.code != 0 {
            libtpu_rs_status_free(strict_hw_st);
        }

        let mut fail_client_out: *mut PJRT_Client = opt_client;
        let synth_pjrt_err = box_pjrt_error(LibTpuError::InvalidArgument {
            parameter: "client",
            reason: String::from("synthetic client create error"),
        });
        let fail_create_st = finalize_ergonomic_client_create(
            synth_pjrt_err,
            ptr::null_mut(),
            ptr::addr_of_mut!(fail_client_out),
        );
        assert_ne!(fail_create_st.code, 0);
        assert!(fail_client_out.is_null());
        libtpu_rs_status_free(fail_create_st);

        let null_sens_st = libtpu_rs_query_hardware_sensor_telemetry(0, ptr::null_mut());
        assert_ne!(null_sens_st.code, 0);
        libtpu_rs_status_free(null_sens_st);

        let mut sens_snap = libtpu_core::hal::LibTpuHardwareSensorTelemetry::default();
        let oob_sens_st =
            libtpu_rs_query_hardware_sensor_telemetry(99, ptr::addr_of_mut!(sens_snap));
        assert_ne!(oob_sens_st.code, 0);
        libtpu_rs_status_free(oob_sens_st);

        let ok_sens_st = libtpu_rs_query_hardware_sensor_telemetry(0, ptr::addr_of_mut!(sens_snap));
        assert_eq!(ok_sens_st.code, 0);
        assert!(sens_snap.thermal_millicelsius > 0);
        assert!(sens_snap.power_milliwatts > 0);
        assert!(sens_snap.hbm_capacity_bytes > 0);

        let null_simd_st = libtpu_rs_query_host_simd_capabilities(ptr::null_mut());
        assert_ne!(null_simd_st.code, 0);
        libtpu_rs_status_free(null_simd_st);

        let mut simd_caps = libtpu_core::hal::LibTpuHostSimdCapabilities::default();
        let ok_simd_st = libtpu_rs_query_host_simd_capabilities(ptr::addr_of_mut!(simd_caps));
        assert_eq!(ok_simd_st.code, 0);
        assert!(simd_caps.active_gemm_workers >= 1);
        assert!(simd_caps.virtual_chip_count >= 1);
        assert!(simd_caps.subteam_threads_per_chip >= 1);
        assert!(simd_caps.emulated_hbm_quota_bytes > 0);

        let null_pci_st = libtpu_rs_query_pci_attachment(opt_client, ptr::null_mut());
        assert_ne!(null_pci_st.code, 0);
        libtpu_rs_status_free(null_pci_st);

        let mut pci_code = 255_u8;
        let cli_pci_st = libtpu_rs_query_pci_attachment(opt_client, ptr::addr_of_mut!(pci_code));
        assert_eq!(cli_pci_st.code, 0);
        assert!(pci_code <= 2);

        let glob_pci_st = libtpu_rs_query_pci_attachment(ptr::null(), ptr::addr_of_mut!(pci_code));
        assert_eq!(glob_pci_st.code, 0);
        assert!(pci_code <= 2);

        let bad_pci_st = query_pci_attachment_with_config(
            Err(LibTpuError::InvalidArgument {
                parameter: "cfg",
                reason: String::from("bad"),
            }),
            ptr::addr_of_mut!(pci_code),
        );
        assert_ne!(bad_pci_st.code, 0);
        libtpu_rs_status_free(bad_pci_st);

        let mut strict_pci_cfg = libtpu_core::config::TpuInitConfig::default();
        let _ = strict_pci_cfg.apply_init_args("--tpu_driver_mode=hardware");
        let strict_pci_st =
            query_pci_attachment_with_config(Ok(strict_pci_cfg), ptr::addr_of_mut!(pci_code));
        if strict_pci_st.code != 0 {
            libtpu_rs_status_free(strict_pci_st);
        }

        let null_comp_status = libtpu_rs_query_compute_provenance(opt_client, 0, ptr::null_mut());
        assert_ne!(null_comp_status.code, 0);
        libtpu_rs_status_free(null_comp_status);

        let mut cprov_code = 255_u8;
        let cli_cprov_st =
            libtpu_rs_query_compute_provenance(opt_client, 0, ptr::addr_of_mut!(cprov_code));
        assert_eq!(cli_cprov_st.code, 0);
        assert!(cprov_code <= 3);

        let glob_cprov_st =
            libtpu_rs_query_compute_provenance(ptr::null(), 0, ptr::addr_of_mut!(cprov_code));
        assert_eq!(glob_cprov_st.code, 0);
        assert!(cprov_code <= 3);

        let proxy_cprov_st = query_compute_provenance_with_config(
            Ok(libtpu_core::config::TpuInitConfig::default()),
            Some("/opt/official/libtpu.so"),
            0,
            ptr::addr_of_mut!(cprov_code),
        );
        assert_eq!(proxy_cprov_st.code, 0);
        assert_eq!(
            cprov_code,
            u8::from(libtpu_core::types::ComputeExecutionProvenance::ExternalPjrtPluginProxy)
        );

        let bad_cprov_st = query_compute_provenance_with_config(
            Err(LibTpuError::InvalidArgument {
                parameter: "cfg",
                reason: String::from("bad"),
            }),
            None,
            0,
            ptr::addr_of_mut!(cprov_code),
        );
        assert_ne!(bad_cprov_st.code, 0);
        libtpu_rs_status_free(bad_cprov_st);

        let mut strict_cprov_cfg = libtpu_core::config::TpuInitConfig::default();
        let _ = strict_cprov_cfg.apply_init_args("--tpu_driver_mode=hardware");
        let strict_cprov_st = query_compute_provenance_with_config(
            Ok(strict_cprov_cfg),
            None,
            0,
            ptr::addr_of_mut!(cprov_code),
        );
        if strict_cprov_st.code != 0 {
            libtpu_rs_status_free(strict_cprov_st);
        }

        let mut gemm_cnt = 0_u64;
        let mut vm_cnt = 0_u64;
        let null_cnt_st =
            libtpu_rs_query_host_emulator_counters(ptr::null_mut(), ptr::addr_of_mut!(vm_cnt));
        assert_ne!(null_cnt_st.code, 0);
        libtpu_rs_status_free(null_cnt_st);
        let ok_cnt_st = libtpu_rs_query_host_emulator_counters(
            ptr::addr_of_mut!(gemm_cnt),
            ptr::addr_of_mut!(vm_cnt),
        );
        assert_eq!(ok_cnt_st.code, 0);
        let _ = (gemm_cnt, vm_cnt);

        libtpu_rs_client_destroy(opt_client);
    }
}

/// Verifies `run_pjrt_v0119_showcase` and `query_execution_backend_with_config` error arms.
#[test]
fn test_showcase_summary_and_forced_backend_failure_branch() {
    let mlir = "module @m { func.func public @main(%x: tensor<4xf32>) -> tensor<4xf32> { %0 = stablehlo.add %x, %x : tensor<4xf32> return %0 : tensor<4xf32> } }";
    let ok_sum = run_pjrt_v0119_showcase_with_program(mlir);
    assert!(ok_sum.is_ok());
    let ok_default = run_pjrt_v0119_showcase();
    assert!(ok_default.is_ok());

    let mut prov_out = 0_u8;
    let cfg_err_st = query_execution_backend_with_config(
        Err(LibTpuError::InvalidArgument {
            parameter: "cfg",
            reason: String::from("forced"),
        }),
        ptr::addr_of_mut!(prov_out),
    );
    assert_ne!(cfg_err_st.code, 0);
    // SAFETY: `cfg_err_st` was returned by `query_execution_backend_with_config`.
    unsafe { libtpu_rs_status_free(cfg_err_st) };

    let mut bad_cfg = libtpu_core::config::TpuInitConfig::default();
    bad_cfg
        .extra_flags
        .insert(String::from("tpu_driver_mode"), String::from("hardware"));
    bad_cfg.visible_devices = Some(vec![DeviceId(9999)]);
    let err_st = query_execution_backend_with_config(Ok(bad_cfg), ptr::addr_of_mut!(prov_out));
    if err_st.code != 0 {
        // SAFETY: `err_st` was returned by `query_execution_backend_with_config`.
        unsafe { libtpu_rs_status_free(err_st) };
    }
}
