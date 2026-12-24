//! Unit tests for `LibtpuSdk_Api` v0.1 (`17` slots), P2P checkpoint loaders, and `XSpace` merge.
#![allow(clippy::items_after_statements)]
#![allow(clippy::too_many_lines)]

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

#[test]
#[allow(clippy::too_many_lines)]
fn test_libtpu_sdk_api_vtable_and_lifecycle() {
    let sdk_ptr = GetLibtpuSdkApi();
    assert!(!sdk_ptr.is_null());
    assert_eq!(PyInit_sdk(), sdk_ptr);
    // SAFETY: Testing all 17 LibtpuSdk_Api entrypoints with null and valid arguments.
    unsafe {
        let sdk = *sdk_ptr;
        assert_eq!(sdk.version_header, 0x0000_0001_0000_0000);

        LibtpuSdk_Error_GetMessage(ptr::null_mut());
        let mut sdk_msg_args = LibtpuSdk_Error_GetMessage_Args {
            error: ptr::null(),
            message: ptr::null(),
            message_size: 0,
        };
        assert_ne!(format!("{sdk_msg_args:?}"), "");
        LibtpuSdk_Error_GetMessage(ptr::addr_of_mut!(sdk_msg_args).cast());
        let sdk_err = LibtpuSdk_Error_GetCode(ptr::null_mut());
        assert!(!sdk_err.is_null());
        assert_ne!(format!("{:?}", *sdk_err), "");
        sdk_msg_args.error = sdk_err;
        LibtpuSdk_Error_GetMessage(ptr::addr_of_mut!(sdk_msg_args).cast());
        assert!(sdk_msg_args.message_size > 0);

        let mut sdk_code_args = LibtpuSdk_Error_GetCode_Args {
            error: ptr::null(),
            code: 0,
            pad: 0,
        };
        assert_ne!(format!("{sdk_code_args:?}"), "");
        drop(Box::from_raw(LibtpuSdk_Error_GetCode(
            ptr::addr_of_mut!(sdk_code_args).cast(),
        )));
        sdk_code_args.error = sdk_err;
        assert!(LibtpuSdk_Error_GetCode(ptr::addr_of_mut!(sdk_code_args).cast()).is_null());
        assert_eq!(sdk_code_args.code, 3);

        LibtpuSdk_Error_Destroy(ptr::null_mut());
        let mut sdk_del_args = LibtpuSdk_Error_Destroy_Args {
            error: ptr::null_mut(),
        };
        assert_ne!(format!("{sdk_del_args:?}"), "");
        LibtpuSdk_Error_Destroy(ptr::addr_of_mut!(sdk_del_args).cast());
        sdk_del_args.error = sdk_err;
        LibtpuSdk_Error_Destroy(ptr::addr_of_mut!(sdk_del_args).cast());

        drop(Box::from_raw(LibtpuSdk_Client_Create(ptr::null_mut())));
        let mut sdk_cli_args = LibtpuSdk_Client_Args {
            client: ptr::null_mut(),
        };
        assert_ne!(format!("{sdk_cli_args:?}"), "");
        assert!(LibtpuSdk_Client_Create(ptr::addr_of_mut!(sdk_cli_args).cast()).is_null());
        let sdk_client = sdk_cli_args.client;
        assert!(!sdk_client.is_null());

        drop(Box::from_raw(LibtpuSdk_GetChipCoordinates(ptr::null_mut())));
        let mut coords_args = LibtpuSdk_GetChipCoordinates_Args {
            client: ptr::null_mut(),
            coords: ptr::null(),
            num_coords: 0,
        };
        assert_ne!(format!("{coords_args:?}"), "");
        drop(Box::from_raw(LibtpuSdk_GetChipCoordinates(
            ptr::addr_of_mut!(coords_args).cast(),
        )));
        coords_args.client = sdk_client;
        assert!(LibtpuSdk_GetChipCoordinates(ptr::addr_of_mut!(coords_args).cast()).is_null());
        assert_eq!(coords_args.num_coords, 4);
        assert_ne!(format!("{:?}", *coords_args.coords), "");

        drop(Box::from_raw(LibtpuSdk_GetHostName(ptr::null_mut())));
        let mut host_args = LibtpuSdk_GetHostName_Args {
            coord: ptr::null(),
            host_name: ptr::null(),
            host_name_size: 0,
        };
        assert_ne!(format!("{host_args:?}"), "");
        drop(Box::from_raw(LibtpuSdk_GetHostName(
            ptr::addr_of_mut!(host_args).cast(),
        )));
        host_args.coord = coords_args.coords;
        assert!(LibtpuSdk_GetHostName(ptr::addr_of_mut!(host_args).cast()).is_null());
        assert!(host_args.host_name_size > 0);

        drop(Box::from_raw(LibtpuSdk_GetChipIndex(ptr::null_mut())));
        let mut cidx_args = LibtpuSdk_GetChipIndex_Args {
            coord: ptr::null(),
            chip_index: -1,
            pad: 0,
        };
        assert_ne!(format!("{cidx_args:?}"), "");
        drop(Box::from_raw(LibtpuSdk_GetChipIndex(
            ptr::addr_of_mut!(cidx_args).cast(),
        )));
        cidx_args.coord = coords_args.coords;
        assert!(LibtpuSdk_GetChipIndex(ptr::addr_of_mut!(cidx_args).cast()).is_null());
        assert_eq!(cidx_args.chip_index, 0);

        drop(Box::from_raw(LibtpuSdk_GetCartesianCoordinates(
            ptr::null_mut(),
        )));
        let mut cart_args = LibtpuSdk_GetCartesianCoordinates_Args {
            coord: ptr::null(),
            coordinates: ptr::null(),
            num_coordinates: 0,
        };
        assert_ne!(format!("{cart_args:?}"), "");
        drop(Box::from_raw(LibtpuSdk_GetCartesianCoordinates(
            ptr::addr_of_mut!(cart_args).cast(),
        )));
        cart_args.coord = coords_args.coords;
        assert!(LibtpuSdk_GetCartesianCoordinates(ptr::addr_of_mut!(cart_args).cast()).is_null());
        assert_eq!(cart_args.num_coordinates, 3);

        drop(Box::from_raw(LibtpuSdk_GetMetric(ptr::null_mut())));
        let mut met_args = LibtpuSdk_GetMetric_Args {
            client: ptr::null_mut(),
            metric_name: ptr::null(),
            metric: ptr::null_mut(),
        };
        assert_ne!(format!("{met_args:?}"), "");
        drop(Box::from_raw(LibtpuSdk_GetMetric(
            ptr::addr_of_mut!(met_args).cast(),
        )));
        met_args.client = sdk_client;
        met_args.metric_name = c"unknown_metric".as_ptr();
        drop(Box::from_raw(LibtpuSdk_GetMetric(
            ptr::addr_of_mut!(met_args).cast(),
        )));
        met_args.metric_name = c"tpu.runtime.hbm.usage_bytes".as_ptr();
        assert!(LibtpuSdk_GetMetric(ptr::addr_of_mut!(met_args).cast()).is_null());
        assert!(!met_args.metric.is_null());
        assert!(LibtpuSdk_GetMetric(ptr::addr_of_mut!(met_args).cast()).is_null());
        assert_eq!((*sdk_cli_args.client).metrics.len(), 1);
        assert_ne!(format!("{:?}", *met_args.metric), "");

        drop(Box::from_raw(LibtpuSdk_GetMetricDescription(
            ptr::null_mut(),
        )));
        let mut mdesc_args = LibtpuSdk_GetMetricDescription_Args {
            metric: ptr::null(),
            description: ptr::null(),
            description_size: 0,
        };
        assert_ne!(format!("{mdesc_args:?}"), "");
        drop(Box::from_raw(LibtpuSdk_GetMetricDescription(
            ptr::addr_of_mut!(mdesc_args).cast(),
        )));
        mdesc_args.metric = met_args.metric;
        assert!(LibtpuSdk_GetMetricDescription(ptr::addr_of_mut!(mdesc_args).cast()).is_null());
        assert!(mdesc_args.description_size > 0);

        drop(Box::from_raw(LibtpuSdk_GetMetricValues(ptr::null_mut())));
        let mut mvals_args = LibtpuSdk_GetMetricValues_Args {
            metric: ptr::null(),
            values: ptr::null(),
            num_values: 0,
        };
        assert_ne!(format!("{mvals_args:?}"), "");
        drop(Box::from_raw(LibtpuSdk_GetMetricValues(
            ptr::addr_of_mut!(mvals_args).cast(),
        )));
        mvals_args.metric = met_args.metric;
        assert!(LibtpuSdk_GetMetricValues(ptr::addr_of_mut!(mvals_args).cast()).is_null());
        assert_eq!(mvals_args.num_values % 4, 0);

        drop(Box::from_raw(LibtpuSdk_GetRuntimeStatus(ptr::null_mut())));
        let mut rstat_args = LibtpuSdk_GetRuntimeStatus_Args {
            client: ptr::null_mut(),
            include_hlo_info: true,
            pad: [0; 7],
            status: ptr::null_mut(),
        };
        assert_ne!(format!("{rstat_args:?}"), "");
        drop(Box::from_raw(LibtpuSdk_GetRuntimeStatus(
            ptr::addr_of_mut!(rstat_args).cast(),
        )));
        rstat_args.client = sdk_client;
        assert!(LibtpuSdk_GetRuntimeStatus(ptr::addr_of_mut!(rstat_args).cast()).is_null());
        assert!(!rstat_args.status.is_null());
        assert_ne!(format!("{:?}", *rstat_args.status), "");

        drop(Box::from_raw(LibtpuSdk_RuntimeStatus_GetCoreStateSummary(
            ptr::null_mut(),
        )));
        let mut sum_args = LibtpuSdk_RuntimeStatus_GetCoreStateSummary_Args {
            status: ptr::null(),
            summary: ptr::null(),
            summary_size: 0,
        };
        assert_ne!(format!("{sum_args:?}"), "");
        drop(Box::from_raw(LibtpuSdk_RuntimeStatus_GetCoreStateSummary(
            ptr::addr_of_mut!(sum_args).cast(),
        )));
        sum_args.status = rstat_args.status;
        assert!(
            LibtpuSdk_RuntimeStatus_GetCoreStateSummary(ptr::addr_of_mut!(sum_args).cast())
                .is_null()
        );
        assert!(sum_args.summary_size > 0);

        drop(Box::from_raw(LibtpuSdk_RuntimeStatus_Destroy(
            ptr::null_mut(),
        )));
        let mut rdel_args = LibtpuSdk_RuntimeStatus_Destroy_Args {
            status: ptr::null_mut(),
        };
        assert_ne!(format!("{rdel_args:?}"), "");
        assert!(LibtpuSdk_RuntimeStatus_Destroy(ptr::addr_of_mut!(rdel_args).cast()).is_null());
        rdel_args.status = rstat_args.status;
        assert!(LibtpuSdk_RuntimeStatus_Destroy(ptr::addr_of_mut!(rdel_args).cast()).is_null());

        drop(Box::from_raw(LibtpuSdk_RegisterDebugCallback(
            ptr::null_mut(),
        )));
        let mut reg_cb_args = LibtpuSdk_RegisterDebugCallback_Args {
            client: ptr::null_mut(),
            callback: None,
            user_data: ptr::null_mut(),
            callback_id: 0,
        };
        assert_ne!(format!("{reg_cb_args:?}"), "");
        drop(Box::from_raw(LibtpuSdk_RegisterDebugCallback(
            ptr::addr_of_mut!(reg_cb_args).cast(),
        )));
        reg_cb_args.client = sdk_client;
        assert!(LibtpuSdk_RegisterDebugCallback(ptr::addr_of_mut!(reg_cb_args).cast()).is_null());
        assert!(reg_cb_args.callback_id > 0);
        assert_eq!(LibtpuSdk_TriggerDebugCallbacks(ptr::null()), 0);
        assert_eq!(LibtpuSdk_TriggerDebugCallbacks(sdk_client), 1);

        /// Test `LibtpuSdk` debug callback incrementing a stack `u32` counter.
        ///
        /// # Arguments
        ///
        /// * `user_data` - Writable `u32*` counter pointer.
        ///
        /// # Safety
        ///
        /// `user_data` must point to a valid, aligned `u32`.
        unsafe extern "C" fn rust_debug_cb(user_data: *mut std::ffi::c_void) {
            // SAFETY: `user_data` points to `cb_counter`.
            unsafe {
                *user_data.cast::<u32>() += 1;
            }
        }
        let mut cb_counter = 0_u32;
        let mut real_cb_args = LibtpuSdk_RegisterDebugCallback_Args {
            client: sdk_client,
            callback: Some(rust_debug_cb),
            user_data: ptr::addr_of_mut!(cb_counter).cast(),
            callback_id: 0,
        };
        assert!(LibtpuSdk_RegisterDebugCallback(ptr::addr_of_mut!(real_cb_args).cast()).is_null());
        assert_eq!(LibtpuSdk_TriggerDebugCallbacks(sdk_client), 2);
        assert_eq!(cb_counter, 1);
        let mut unreg_real = LibtpuSdk_UnregisterDebugCallback_Args {
            client: sdk_client,
            callback_id: real_cb_args.callback_id,
        };
        assert!(LibtpuSdk_UnregisterDebugCallback(ptr::addr_of_mut!(unreg_real).cast()).is_null());

        drop(Box::from_raw(LibtpuSdk_UnregisterDebugCallback(
            ptr::null_mut(),
        )));
        let mut unreg_cb_args = LibtpuSdk_UnregisterDebugCallback_Args {
            client: ptr::null_mut(),
            callback_id: reg_cb_args.callback_id,
        };
        assert_ne!(format!("{unreg_cb_args:?}"), "");
        drop(Box::from_raw(LibtpuSdk_UnregisterDebugCallback(
            ptr::addr_of_mut!(unreg_cb_args).cast(),
        )));
        unreg_cb_args.client = sdk_client;
        assert!(
            LibtpuSdk_UnregisterDebugCallback(ptr::addr_of_mut!(unreg_cb_args).cast()).is_null()
        );
        drop(Box::from_raw(LibtpuSdk_UnregisterDebugCallback(
            ptr::addr_of_mut!(unreg_cb_args).cast(),
        )));

        drop(Box::from_raw(LibtpuSdk_Client_Destroy(ptr::null_mut())));
        let mut null_cli_args = LibtpuSdk_Client_Args {
            client: ptr::null_mut(),
        };
        drop(Box::from_raw(LibtpuSdk_Client_Destroy(
            ptr::addr_of_mut!(null_cli_args).cast(),
        )));
        assert!(LibtpuSdk_Client_Destroy(ptr::addr_of_mut!(sdk_cli_args).cast()).is_null());

        // Phase 2 §5.3 `libtpu_rs_load_safetensors_sharded_p2p` all branches
        let null_st = libtpu_rs_load_safetensors_sharded_p2p(ptr::null_mut());
        assert_ne!(null_st.code, 0);
        libtpu_rs_status_free(null_st);

        let mut pjrt_cli: *mut PJRT_Client = ptr::null_mut();
        assert_eq!(libtpu_rs_client_create(ptr::addr_of_mut!(pjrt_cli)).code, 0);
        let dev_ids = [0_u32];
        let mut out_handles: [*mut PJRT_Buffer; 1] = [ptr::null_mut()];

        let mut small_args = LibTpuSafetensorsP2pLoadArgs {
            struct_size: 16,
            client: pjrt_cli,
            file_path: c"/tmp/x.safetensors".as_ptr(),
            tensor_name: c"w".as_ptr(),
            device_ids: dev_ids.as_ptr(),
            num_devices: 1,
            placement: 0,
            strict_p2p: false,
            reserved_pad: [0; 6],
            buffers_out: out_handles.as_mut_ptr(),
        };
        assert_ne!(format!("{small_args:?}"), "");
        let small_st = libtpu_rs_load_safetensors_sharded_p2p(ptr::addr_of_mut!(small_args));
        assert_ne!(small_st.code, 0);
        libtpu_rs_status_free(small_st);

        small_args.struct_size = std::mem::size_of::<LibTpuSafetensorsP2pLoadArgs>();
        small_args.num_devices = 0;
        let zero_dev_st = libtpu_rs_load_safetensors_sharded_p2p(ptr::addr_of_mut!(small_args));
        assert_ne!(zero_dev_st.code, 0);
        libtpu_rs_status_free(zero_dev_st);

        small_args.client = ptr::null_mut();
        small_args.num_devices = 1;
        let null_field_st = libtpu_rs_load_safetensors_sharded_p2p(ptr::addr_of_mut!(small_args));
        assert_ne!(null_field_st.code, 0);
        libtpu_rs_status_free(null_field_st);

        small_args.client = pjrt_cli;
        small_args.placement = 9;
        let bad_place_st = libtpu_rs_load_safetensors_sharded_p2p(ptr::addr_of_mut!(small_args));
        assert_ne!(bad_place_st.code, 0);
        libtpu_rs_status_free(bad_place_st);

        let bad_utf8: [u8; 2] = [0xFF, 0x00];
        small_args.placement = 0;
        small_args.file_path = bad_utf8.as_ptr().cast();
        let bad_path_st = libtpu_rs_load_safetensors_sharded_p2p(ptr::addr_of_mut!(small_args));
        assert_ne!(bad_path_st.code, 0);
        libtpu_rs_status_free(bad_path_st);

        small_args.file_path = c"/tmp/x.safetensors".as_ptr();
        small_args.tensor_name = bad_utf8.as_ptr().cast();
        let bad_tname_st = libtpu_rs_load_safetensors_sharded_p2p(ptr::addr_of_mut!(small_args));
        assert_ne!(bad_tname_st.code, 0);
        libtpu_rs_status_free(bad_tname_st);

        let st_tmp =
            std::env::temp_dir().join(format!("libtpu_sdk_st_{}.safetensors", std::process::id()));
        let mut f32_payload = Vec::new();
        for val in [3.5_f32, 7.0, 10.5, 14.0] {
            f32_payload.extend_from_slice(&val.to_le_bytes());
        }
        let st_bytes = libtpu_core::hal::encode_safetensors_checkpoint_bytes(&[(
            "layer0.weight",
            "F32",
            &[2, 2],
            &f32_payload,
        )]);
        let _ = std::fs::write(&st_tmp, &st_bytes);
        let c_st_path = CString::new(st_tmp.to_string_lossy().as_bytes()).unwrap_or_default();

        small_args.file_path = c_st_path.as_ptr();
        small_args.tensor_name = c"layer0.weight".as_ptr();
        small_args.strict_p2p = true;
        let strict_err_st = libtpu_rs_load_safetensors_sharded_p2p(ptr::addr_of_mut!(small_args));
        assert_ne!(strict_err_st.code, 0);
        libtpu_rs_status_free(strict_err_st);

        small_args.strict_p2p = false;
        let ok_st = libtpu_rs_load_safetensors_sharded_p2p(ptr::addr_of_mut!(small_args));
        assert_eq!(ok_st.code, 0);
        let mut host_vals = [0.0_f32; 4];
        assert_eq!(
            libtpu_rs_buffer_to_host(out_handles[0], host_vals.as_mut_ptr().cast(), 16).code,
            0
        );
        assert!((host_vals[0] - 3.5_f32).abs() < 1e-6);
        assert!((host_vals[3] - 14.0_f32).abs() < 1e-6);
        libtpu_rs_buffer_destroy(out_handles[0]);
        let _ = std::fs::remove_file(&st_tmp);

        // Phase 2 §5.3 `libtpu_rs_load_orbax_ocdbt_sharded_p2p` all branches
        let null_orb_st = libtpu_rs_load_orbax_ocdbt_sharded_p2p(ptr::null_mut());
        assert_ne!(null_orb_st.code, 0);
        libtpu_rs_status_free(null_orb_st);

        let mut orb_out_handles: [*mut PJRT_Buffer; 1] = [ptr::null_mut()];
        let mut orb_args = LibTpuOrbaxP2pLoadArgs {
            struct_size: 16,
            client: pjrt_cli,
            manifest_path: c"/tmp/x.ocdbt".as_ptr(),
            array_key: c"w".as_ptr(),
            device_ids: dev_ids.as_ptr(),
            num_devices: 1,
            placement: 0,
            strict_p2p: false,
            reserved_pad: [0; 6],
            buffers_out: orb_out_handles.as_mut_ptr(),
        };
        assert_ne!(format!("{orb_args:?}"), "");
        let s1 = libtpu_rs_load_orbax_ocdbt_sharded_p2p(ptr::addr_of_mut!(orb_args));
        assert_ne!(s1.code, 0);
        libtpu_rs_status_free(s1);

        orb_args.struct_size = std::mem::size_of::<LibTpuOrbaxP2pLoadArgs>();
        orb_args.num_devices = 0;
        let s2 = libtpu_rs_load_orbax_ocdbt_sharded_p2p(ptr::addr_of_mut!(orb_args));
        assert_ne!(s2.code, 0);
        libtpu_rs_status_free(s2);

        orb_args.client = ptr::null_mut();
        orb_args.num_devices = 1;
        let s3 = libtpu_rs_load_orbax_ocdbt_sharded_p2p(ptr::addr_of_mut!(orb_args));
        assert_ne!(s3.code, 0);
        libtpu_rs_status_free(s3);

        orb_args.client = pjrt_cli;
        orb_args.placement = 9;
        let s4 = libtpu_rs_load_orbax_ocdbt_sharded_p2p(ptr::addr_of_mut!(orb_args));
        assert_ne!(s4.code, 0);
        libtpu_rs_status_free(s4);

        orb_args.placement = 0;
        orb_args.manifest_path = bad_utf8.as_ptr().cast();
        let s5 = libtpu_rs_load_orbax_ocdbt_sharded_p2p(ptr::addr_of_mut!(orb_args));
        assert_ne!(s5.code, 0);
        libtpu_rs_status_free(s5);

        orb_args.manifest_path = c"/tmp/x.ocdbt".as_ptr();
        orb_args.array_key = bad_utf8.as_ptr().cast();
        let s6 = libtpu_rs_load_orbax_ocdbt_sharded_p2p(ptr::addr_of_mut!(orb_args));
        assert_ne!(s6.code, 0);
        libtpu_rs_status_free(s6);

        let orb_tmp =
            std::env::temp_dir().join(format!("libtpu_sdk_orb_{}.ocdbt", std::process::id()));
        let orb_bytes = libtpu_core::hal::encode_orbax_ocdbt_checkpoint_bytes(&[(
            "layer0.weight",
            "float32",
            &[2, 2],
            &f32_payload,
        )]);
        let _ = std::fs::write(&orb_tmp, &orb_bytes);
        let c_orb_path = CString::new(orb_tmp.to_string_lossy().as_bytes()).unwrap_or_default();
        orb_args.manifest_path = c_orb_path.as_ptr();
        orb_args.array_key = c"layer0.weight".as_ptr();
        orb_args.strict_p2p = true;
        let s7 = libtpu_rs_load_orbax_ocdbt_sharded_p2p(ptr::addr_of_mut!(orb_args));
        assert_ne!(s7.code, 0);
        libtpu_rs_status_free(s7);

        orb_args.strict_p2p = false;
        assert_eq!(
            libtpu_rs_load_orbax_ocdbt_sharded_p2p(ptr::addr_of_mut!(orb_args)).code,
            0
        );
        libtpu_rs_buffer_destroy(orb_out_handles[0]);
        let _ = std::fs::remove_file(&orb_tmp);

        // Phase 5 §8.3 `libtpu_rs_merge_multihost_xspace_pb` all branches
        let null_xsp = libtpu_rs_merge_multihost_xspace_pb(ptr::null_mut());
        assert_ne!(null_xsp.code, 0);
        libtpu_rs_status_free(null_xsp);

        let h_ids = [0_u32, 1_u32];
        let bad_ptps = [0_i64, 200_i64];
        let good_ptps = [-4_i64, 6_i64];
        let dummy_b = [0_u8; 1];
        let pb_ptrs: [*const u8; 2] = [dummy_b.as_ptr(), ptr::null()];
        let mut pb_lens = [0_usize, 4_usize];
        let mut merged_len = 0_usize;
        let mut xsp_args = LibTpuMultiHostXSpaceMergeArgs {
            struct_size: 16,
            pod_slice_id: 3,
            num_hosts: 2,
            skew_budget_ns: 50,
            host_ids: h_ids.as_ptr(),
            ptp_offsets_ns: bad_ptps.as_ptr(),
            xspace_ptrs: pb_ptrs.as_ptr(),
            xspace_lens: pb_lens.as_ptr(),
            out_bytes: ptr::null_mut(),
            max_out_len: 0,
            out_len: ptr::addr_of_mut!(merged_len),
        };
        assert_ne!(format!("{xsp_args:?}"), "");
        let xs1 = libtpu_rs_merge_multihost_xspace_pb(ptr::addr_of_mut!(xsp_args));
        assert_ne!(xs1.code, 0);
        libtpu_rs_status_free(xs1);

        xsp_args.struct_size = std::mem::size_of::<LibTpuMultiHostXSpaceMergeArgs>();
        xsp_args.num_hosts = 0;
        let xs2 = libtpu_rs_merge_multihost_xspace_pb(ptr::addr_of_mut!(xsp_args));
        assert_ne!(xs2.code, 0);
        libtpu_rs_status_free(xs2);

        xsp_args.num_hosts = 2;
        xsp_args.out_len = ptr::null_mut();
        let xs3 = libtpu_rs_merge_multihost_xspace_pb(ptr::addr_of_mut!(xsp_args));
        assert_ne!(xs3.code, 0);
        libtpu_rs_status_free(xs3);

        xsp_args.out_len = ptr::addr_of_mut!(merged_len);
        let xs4 = libtpu_rs_merge_multihost_xspace_pb(ptr::addr_of_mut!(xsp_args));
        assert_ne!(xs4.code, 0);
        libtpu_rs_status_free(xs4);

        pb_lens = [0_usize, 0_usize];
        xsp_args.xspace_lens = pb_lens.as_ptr();
        let xs5 = libtpu_rs_merge_multihost_xspace_pb(ptr::addr_of_mut!(xsp_args));
        assert_ne!(xs5.code, 0);
        libtpu_rs_status_free(xs5);

        xsp_args.ptp_offsets_ns = good_ptps.as_ptr();
        assert_eq!(
            libtpu_rs_merge_multihost_xspace_pb(ptr::addr_of_mut!(xsp_args)).code,
            0
        );
        assert!(merged_len > 0);

        let mut out_vec = vec![0_u8; merged_len];
        xsp_args.out_bytes = out_vec.as_mut_ptr();
        xsp_args.max_out_len = 1;
        let xs6 = libtpu_rs_merge_multihost_xspace_pb(ptr::addr_of_mut!(xsp_args));
        assert_ne!(xs6.code, 0);
        libtpu_rs_status_free(xs6);

        use libtpu_core::proto::ProtoSchemaMessage as _;
        let mut host0_xspace = libtpu_core::proto::XSpaceProto::default();
        host0_xspace.hostnames.push(String::from("host0"));
        let valid_host0_pb = host0_xspace.encode_proto();
        let real_ptrs: [*const u8; 2] = [valid_host0_pb.as_ptr(), dummy_b.as_ptr()];
        let real_lens = [valid_host0_pb.len(), 0_usize];
        xsp_args.xspace_ptrs = real_ptrs.as_ptr();
        xsp_args.xspace_lens = real_lens.as_ptr();
        xsp_args.max_out_len = out_vec.len();
        assert_eq!(
            libtpu_rs_merge_multihost_xspace_pb(ptr::addr_of_mut!(xsp_args)).code,
            0
        );

        // Phase 5 §8.3 `libtpu_rs_merge_multihost_xspace` (multi-rack PTP/OCS + `/ocs:CircuitSwitch`) all branches
        let mr_null = libtpu_rs_merge_multihost_xspace(ptr::null_mut());
        assert_ne!(mr_null.code, 0);
        libtpu_rs_status_free(mr_null);

        xsp_args.struct_size = 16;
        let bad_size_st = libtpu_rs_merge_multihost_xspace(ptr::addr_of_mut!(xsp_args));
        assert_ne!(bad_size_st.code, 0);
        libtpu_rs_status_free(bad_size_st);

        xsp_args.struct_size = std::mem::size_of::<LibTpuMultiHostXSpaceMergeArgs>();
        xsp_args.num_hosts = 0;
        let zero_hosts_st = libtpu_rs_merge_multihost_xspace(ptr::addr_of_mut!(xsp_args));
        assert_ne!(zero_hosts_st.code, 0);
        libtpu_rs_status_free(zero_hosts_st);

        xsp_args.num_hosts = 2;
        xsp_args.out_len = ptr::null_mut();
        let null_out_len_st = libtpu_rs_merge_multihost_xspace(ptr::addr_of_mut!(xsp_args));
        assert_ne!(null_out_len_st.code, 0);
        libtpu_rs_status_free(null_out_len_st);

        xsp_args.out_len = ptr::addr_of_mut!(merged_len);
        xsp_args.xspace_ptrs = pb_ptrs.as_ptr();
        let bad_mr_lens = [0_usize, 4_usize];
        xsp_args.xspace_lens = bad_mr_lens.as_ptr();
        let null_ptr_st = libtpu_rs_merge_multihost_xspace(ptr::addr_of_mut!(xsp_args));
        assert_ne!(null_ptr_st.code, 0);
        libtpu_rs_status_free(null_ptr_st);

        xsp_args.xspace_ptrs = real_ptrs.as_ptr();
        xsp_args.xspace_lens = real_lens.as_ptr();
        xsp_args.ptp_offsets_ns = bad_ptps.as_ptr();
        let skew_budget_st = libtpu_rs_merge_multihost_xspace(ptr::addr_of_mut!(xsp_args));
        assert_ne!(skew_budget_st.code, 0);
        libtpu_rs_status_free(skew_budget_st);

        xsp_args.ptp_offsets_ns = good_ptps.as_ptr();
        xsp_args.out_bytes = ptr::null_mut();
        xsp_args.max_out_len = 0;
        assert_eq!(
            libtpu_rs_merge_multihost_xspace(ptr::addr_of_mut!(xsp_args)).code,
            0
        );
        let mut mr_buf = vec![0_u8; merged_len];
        xsp_args.out_bytes = mr_buf.as_mut_ptr();
        xsp_args.max_out_len = 1;
        let mr_short = libtpu_rs_merge_multihost_xspace(ptr::addr_of_mut!(xsp_args));
        assert_ne!(mr_short.code, 0);
        libtpu_rs_status_free(mr_short);

        xsp_args.max_out_len = mr_buf.len();
        assert_eq!(
            libtpu_rs_merge_multihost_xspace(ptr::addr_of_mut!(xsp_args)).code,
            0
        );

        libtpu_rs_client_destroy(pjrt_cli);
    }
}
