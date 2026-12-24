//! Exhaustive `PJRT_Megascale_*` (33 slots) and `PJRT_TpuTopology_*` (32 slots) tests.

#![allow(
    clippy::cognitive_complexity,
    clippy::too_many_lines,
    clippy::similar_names,
    clippy::items_after_statements,
    clippy::float_cmp
)]

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

/// Exercises all 33 `PJRT_Megascale_*` slots and all 32 `PJRT_TpuTopology_*` slots
/// across both valid handles and null/error edge cases.
#[test]
fn test_megascale_and_topology_exhaustive_lifecycles() {
    use crate::pjrt_client_api::{
        PJRT_TopologyDescription_Create, PJRT_TopologyDescription_Destroy,
    };
    use crate::pjrt_types::{
        PJRT_TopologyDescription_Create_Args, PJRT_TopologyDescription_Destroy_Args,
    };

    // SAFETY: All FFI argument structs are stack-allocated with exact `struct_size` and valid pointers.
    unsafe {
        let mut client_args = PJRT_Client_Create_Args {
            struct_size: size_of::<PJRT_Client_Create_Args>(),
            extension_start: ptr::null_mut(),
            create_options: ptr::null(),
            num_options: 0,
            kv_get_callback: ptr::null(),
            kv_get_user_arg: ptr::null_mut(),
            kv_put_callback: None,
            kv_put_user_arg: ptr::null_mut(),
            client: ptr::null_mut(),
            kv_try_get_callback: ptr::null(),
            kv_try_get_user_arg: ptr::null_mut(),
        };
        assert!(PJRT_Client_Create(ptr::addr_of_mut!(client_args).cast()).is_null());
        let client = client_args.client;

        let mut topo_create = PJRT_TopologyDescription_Create_Args {
            struct_size: size_of::<PJRT_TopologyDescription_Create_Args>(),
            extension_start: ptr::null_mut(),
            topology_name: c"v5p".as_ptr(),
            topology_name_size: 3,
            create_options: ptr::null(),
            num_options: 0,
            topology: ptr::null_mut(),
        };
        assert!(PJRT_TopologyDescription_Create(ptr::addr_of_mut!(topo_create).cast()).is_null());
        let topo = topo_create.topology.cast_const();

        // --- Megascale 33-slot lifecycle ---
        let mut set_tr = PJRT_Megascale_SetTransportType_Args {
            struct_size: size_of::<PJRT_Megascale_SetTransportType_Args>(),
            extension_start: ptr::null_mut(),
            requested_transport_type: 2,
            transport_type_out: 0,
        };
        assert!(PJRT_Megascale_SetTransportType(ptr::addr_of_mut!(set_tr).cast()).is_null());
        assert_eq!(set_tr.transport_type_out, 2);
        set_tr.requested_transport_type = 99;
        assert!(PJRT_Megascale_SetTransportType(ptr::addr_of_mut!(set_tr).cast()).is_null());
        assert_eq!(set_tr.transport_type_out, 99);

        let mut ctx_create = PJRT_Megascale_CreateClientContextFromPjRtClient_Args {
            struct_size: size_of::<PJRT_Megascale_CreateClientContextFromPjRtClient_Args>(),
            extension_start: ptr::null_mut(),
            client,
            context_out: ptr::null_mut(),
        };
        assert!(PJRT_Megascale_CreateClientContext(ptr::addr_of_mut!(ctx_create).cast()).is_null());
        let ctx1 = ctx_create.context_out;
        assert!(!ctx1.is_null());

        let mut def_cfg = PJRT_Megascale_CreateAoTMegascaleConfig_Args {
            struct_size: size_of::<PJRT_Megascale_CreateAoTMegascaleConfig_Args>(),
            extension_start: ptr::null_mut(),
            topology: topo,
            config_out: ptr::null_mut(),
        };
        assert!(PJRT_Megascale_CreateDefaultConfig(ptr::addr_of_mut!(def_cfg).cast()).is_null());
        let ms_cfg0 = def_cfg.config_out;
        assert!(!ms_cfg0.is_null());

        let mut aot_cfg = PJRT_Megascale_CreateAoTMegascaleConfig_Args {
            struct_size: size_of::<PJRT_Megascale_CreateAoTMegascaleConfig_Args>(),
            extension_start: ptr::null_mut(),
            topology: topo,
            config_out: ptr::null_mut(),
        };
        assert!(PJRT_Megascale_CreateAotConfig(ptr::addr_of_mut!(aot_cfg).cast()).is_null());
        let ms_cfg1 = aot_cfg.config_out;

        let mut ms_create = PJRT_Megascale_CreateMultiSliceConfig_Args {
            struct_size: size_of::<PJRT_Megascale_CreateMultiSliceConfig_Args>(),
            extension_start: ptr::null_mut(),
            topology: ptr::null(),
            config_out: ptr::null_mut(),
        };
        assert!(
            PJRT_Megascale_CreateMultiSliceConfig(ptr::addr_of_mut!(ms_create).cast()).is_null()
        );
        let ms_cfg2 = ms_create.config_out;

        for cfg_ptr in [ms_cfg1.cast_const(), ptr::null()] {
            let mut ns = PJRT_Megascale_ConfigNumSlices_Args {
                struct_size: size_of::<PJRT_Megascale_ConfigNumSlices_Args>(),
                extension_start: ptr::null_mut(),
                config: cfg_ptr,
                num_slices: 0,
            };
            assert!(PJRT_Megascale_ConfigNumSlices(ptr::addr_of_mut!(ns).cast()).is_null());
            assert!(ns.num_slices >= 1);

            let mut nd = PJRT_Megascale_ConfigNumDevicesPerSlice_Args {
                struct_size: size_of::<PJRT_Megascale_ConfigNumDevicesPerSlice_Args>(),
                extension_start: ptr::null_mut(),
                config: cfg_ptr,
                num_devices_per_slice: 0,
            };
            assert!(
                PJRT_Megascale_ConfigNumDevicesPerSlice(ptr::addr_of_mut!(nd).cast()).is_null()
            );
            assert!(nd.num_devices_per_slice >= 1);

            let mut sid = PJRT_Megascale_ConfigSliceId_Args {
                struct_size: size_of::<PJRT_Megascale_ConfigSliceId_Args>(),
                extension_start: ptr::null_mut(),
                config: cfg_ptr,
                slice_id: 99,
            };
            assert!(PJRT_Megascale_ConfigSliceId(ptr::addr_of_mut!(sid).cast()).is_null());

            let mut kv = PJRT_Megascale_ConfigSerializedSliceKeyValue_Args {
                struct_size: size_of::<PJRT_Megascale_ConfigSerializedSliceKeyValue_Args>(),
                extension_start: ptr::null_mut(),
                config: cfg_ptr,
                serialized_kv_out: 0,
                num_entries_out: 0,
            };
            assert!(
                PJRT_Megascale_ConfigSerializedSliceKeyValue(ptr::addr_of_mut!(kv).cast())
                    .is_null()
            );
            assert!(kv.serialized_kv_out > 0);
        }

        // MultiSlice null-config fallbacks + Megascale ConfigSerialize / DeserializeMultiSliceConfig
        let mut ms_ns_null = PJRT_MultiSlice_Config_NumSlices_Args {
            struct_size: size_of::<PJRT_MultiSlice_Config_NumSlices_Args>(),
            extension_start: ptr::null_mut(),
            config: ptr::null(),
            num_slices: 0,
        };
        assert!(PJRT_MultiSlice_Config_NumSlices(ptr::addr_of_mut!(ms_ns_null).cast()).is_null());
        let mut ms_del_null = PJRT_MultiSlice_Config_Destroy_Args {
            struct_size: size_of::<PJRT_MultiSlice_Config_Destroy_Args>(),
            extension_start: ptr::null_mut(),
            config: ptr::null_mut(),
        };
        assert!(PJRT_MultiSlice_Config_Destroy(ptr::addr_of_mut!(ms_del_null).cast()).is_null());

        let mut cfg_ser = PJRT_MultiSlice_Config_Serialize_Args {
            struct_size: size_of::<PJRT_MultiSlice_Config_Serialize_Args>(),
            extension_start: ptr::null_mut(),
            config: ms_cfg1.cast_const(),
            serialized_bytes: ptr::null(),
            serialized_bytes_size: 0,
            serialized_config: ptr::null_mut(),
        };
        assert!(PJRT_Megascale_ConfigSerialize(ptr::addr_of_mut!(cfg_ser).cast()).is_null());
        pjrt_serialized_artifact_deleter(cfg_ser.serialized_config);

        let mut cfg_deser = PJRT_Megascale_DeserializeMultiSliceConfig_Args {
            struct_size: size_of::<PJRT_Megascale_DeserializeMultiSliceConfig_Args>(),
            extension_start: ptr::null_mut(),
            serialized_bytes: ptr::null(),
            config_out: ptr::null_mut(),
        };
        assert!(
            PJRT_Megascale_DeserializeMultiSliceConfig(ptr::addr_of_mut!(cfg_deser).cast())
                .is_null()
        );
        let ms_cfg3 = cfg_deser.config_out;

        // 0.0.53.1 new Megascale slots (29..32)
        let mut disc = PJRT_Megascale_DiscoverSlices_Args {
            struct_size: size_of::<PJRT_Megascale_DiscoverSlices_Args>(),
            client_context: ctx1,
            multi_slice_config: ptr::null_mut(),
        };
        assert!(PJRT_Megascale_DiscoverSlices(ptr::addr_of_mut!(disc).cast()).is_null());
        let ms_cfg4 = disc.multi_slice_config;

        for (sz_lh, cfg_p) in [(20_usize, ms_cfg1.cast_const()), (24, ptr::null())] {
            let mut inc = PJRT_Megascale_MultiSliceConfig_GetIncarnationId_Args {
                struct_size: size_of::<PJRT_Megascale_MultiSliceConfig_GetIncarnationId_Args>(),
                config: cfg_p,
                incarnation_id: 0,
            };
            assert!(
                PJRT_Megascale_MultiSliceConfig_GetIncarnationId(ptr::addr_of_mut!(inc).cast())
                    .is_null()
            );
            assert!(inc.incarnation_id >= 1);

            let mut lh = PJRT_Megascale_MultiSliceConfig_GetLocalHostId_Args {
                struct_size: sz_lh,
                config: cfg_p,
                local_host_id: -1,
                pad: 0,
            };
            assert!(
                PJRT_Megascale_MultiSliceConfig_GetLocalHostId(ptr::addr_of_mut!(lh).cast())
                    .is_null()
            );

            let mut nh = PJRT_Megascale_MultiSliceConfig_GetNumHosts_Args {
                struct_size: sz_lh,
                config: cfg_p,
                num_hosts: 0,
                pad: 0,
            };
            assert!(
                PJRT_Megascale_MultiSliceConfig_GetNumHosts(ptr::addr_of_mut!(nh).cast()).is_null()
            );
            assert!(nh.num_hosts >= 1);
        }
        assert_and_free_pjrt_error(
            PJRT_Megascale_MultiSliceConfig_GetLocalHostId(ptr::null_mut()),
            3,
        );
        assert_and_free_pjrt_error(
            PJRT_Megascale_MultiSliceConfig_GetNumHosts(ptr::null_mut()),
            3,
        );
        let mut undersized_lh = PJRT_Megascale_MultiSliceConfig_GetLocalHostId_Args {
            struct_size: 8,
            config: ms_cfg1.cast_const(),
            local_host_id: 0,
            pad: 0,
        };
        assert_and_free_pjrt_error(
            PJRT_Megascale_MultiSliceConfig_GetLocalHostId(ptr::addr_of_mut!(undersized_lh).cast()),
            3,
        );
        let mut undersized_nh = PJRT_Megascale_MultiSliceConfig_GetNumHosts_Args {
            struct_size: 8,
            config: ms_cfg1.cast_const(),
            num_hosts: 0,
            pad: 0,
        };
        assert_and_free_pjrt_error(
            PJRT_Megascale_MultiSliceConfig_GetNumHosts(ptr::addr_of_mut!(undersized_nh).cast()),
            3,
        );

        let mut gb = PJRT_Megascale_GlobalBarrier_Args {
            struct_size: size_of::<PJRT_Megascale_GlobalBarrier_Args>(),
            config: ms_cfg1.cast_const(),
            barrier_id: c"step_barrier".as_ptr(),
            barrier_id_size: 12,
            timeout_ms: 1000,
        };
        assert!(PJRT_Megascale_GlobalBarrier(ptr::addr_of_mut!(gb).cast()).is_null());
        gb.barrier_id = ptr::null();
        assert!(PJRT_Megascale_GlobalBarrier(ptr::addr_of_mut!(gb).cast()).is_null());
        gb.timeout_ms = -5;
        assert_and_free_pjrt_error(
            PJRT_Megascale_GlobalBarrier(ptr::addr_of_mut!(gb).cast()),
            3,
        );

        // Remaining Megascale context & barrier & metrics & error-handler slots
        let mut addrs = PJRT_Megascale_Addresses_Args {
            struct_size: size_of::<PJRT_Megascale_Addresses_Args>(),
            extension_start: ptr::null_mut(),
            context: ctx1,
            num_addresses: 0,
        };
        assert!(PJRT_Megascale_Addresses(ptr::addr_of_mut!(addrs).cast()).is_null());

        for c_opt in [ctx1, ptr::null_mut()] {
            let mut bar = PJRT_Megascale_Barrier_Args {
                struct_size: size_of::<PJRT_Megascale_Barrier_Args>(),
                extension_start: ptr::null_mut(),
                context: c_opt,
                completed_barriers: 0,
            };
            assert!(PJRT_Megascale_Barrier(ptr::addr_of_mut!(bar).cast()).is_null());
            assert!(bar.completed_barriers >= 1);

            let mut cm = PJRT_Megascale_CollectMetrics_Args {
                struct_size: size_of::<PJRT_Megascale_CollectMetrics_Args>(),
                extension_start: ptr::null_mut(),
                context: c_opt,
                serialized_metrics_ptr: ptr::null(),
                serialized_metrics_size: 0,
            };
            assert!(PJRT_Megascale_CollectMetrics(ptr::addr_of_mut!(cm).cast()).is_null());
            assert!(!cm.serialized_metrics_ptr.is_null());

            let mut gtr = PJRT_Megascale_GetTransportType_Args {
                struct_size: size_of::<PJRT_Megascale_GetTransportType_Args>(),
                extension_start: ptr::null_mut(),
                context: c_opt,
                transport_type_out: 99,
            };
            assert!(PJRT_Megascale_GetTransportType(ptr::addr_of_mut!(gtr).cast()).is_null());

            let mut rm = PJRT_Megascale_ResetMetrics_Args {
                struct_size: size_of::<PJRT_Megascale_ResetMetrics_Args>(),
                extension_start: ptr::null_mut(),
                handle: c_opt,
            };
            assert!(PJRT_Megascale_ResetMetrics(ptr::addr_of_mut!(rm).cast()).is_null());

            let mut ac = PJRT_Megascale_AbortCollectives_Args {
                struct_size: size_of::<PJRT_Megascale_AbortCollectives_Args>(),
                extension_start: ptr::null_mut(),
                handle: c_opt,
            };
            assert!(PJRT_Megascale_AbortCollectives(ptr::addr_of_mut!(ac).cast()).is_null());
        }

        let mut wbar = PJRT_Megascale_WaitForBarrier_Args {
            struct_size: size_of::<PJRT_Megascale_WaitForBarrier_Args>(),
            extension_start: ptr::null_mut(),
            handle: ctx1,
        };
        assert!(PJRT_Megascale_WaitForBarrier(ptr::addr_of_mut!(wbar).cast()).is_null());

        let mut dcn = PJRT_Megascale_GetDcnTopology_Args {
            struct_size: size_of::<PJRT_Megascale_GetDcnTopology_Args>(),
            extension_start: ptr::null_mut(),
            context: ctx1,
            serialized_size: 0,
        };
        assert!(PJRT_Megascale_GetDcnTopology(ptr::addr_of_mut!(dcn).cast()).is_null());
        assert!(dcn.serialized_size > 0);

        let mut gsid = PJRT_Megascale_GetSliceId_Args {
            struct_size: size_of::<PJRT_Megascale_GetSliceId_Args>(),
            extension_start: ptr::null_mut(),
            context: ctx1,
            slice_id: 99,
        };
        assert!(PJRT_Megascale_GetSliceId(ptr::addr_of_mut!(gsid).cast()).is_null());

        let mut gns = PJRT_Megascale_GetNumSlices_Args {
            struct_size: size_of::<PJRT_Megascale_GetNumSlices_Args>(),
            extension_start: ptr::null_mut(),
            context: ctx1,
            num_slices: 0,
        };
        assert!(PJRT_Megascale_GetNumSlices(ptr::addr_of_mut!(gns).cast()).is_null());

        let mut islice = PJRT_Megascale_InitializeSlice_Args {
            struct_size: size_of::<PJRT_Megascale_InitializeSlice_Args>(),
            extension_start: ptr::null_mut(),
            context: ctx1,
            status_out: 0,
        };
        assert!(PJRT_Megascale_InitializeSlice(ptr::addr_of_mut!(islice).cast()).is_null());
        assert_eq!(islice.status_out, 1);

        let mut fslice = PJRT_Megascale_FinalizeSlice_Args {
            struct_size: size_of::<PJRT_Megascale_FinalizeSlice_Args>(),
            extension_start: ptr::null_mut(),
            handle: ctx1,
        };
        assert!(PJRT_Megascale_FinalizeSlice(ptr::addr_of_mut!(fslice).cast()).is_null());

        let mut reg_eh = PJRT_Megascale_RegisterErrorHandler_Args {
            struct_size: size_of::<PJRT_Megascale_RegisterErrorHandler_Args>(),
            extension_start: ptr::null_mut(),
            callback_fn: Some(dummy_megascale_err_cb),
            handler_id_out: 0,
        };
        assert!(PJRT_Megascale_RegisterErrorHandler(ptr::addr_of_mut!(reg_eh).cast()).is_null());
        let mut unreg_eh = PJRT_Megascale_UnregisterErrorHandler_Args {
            struct_size: size_of::<PJRT_Megascale_UnregisterErrorHandler_Args>(),
            extension_start: ptr::null_mut(),
            handle: ptr::null_mut(),
        };
        assert!(
            PJRT_Megascale_UnregisterErrorHandler(ptr::addr_of_mut!(unreg_eh).cast()).is_null()
        );

        let mut log_err = PJRT_Megascale_LogError_Args {
            struct_size: size_of::<PJRT_Megascale_LogError_Args>(),
            extension_start: ptr::null_mut(),
            handle: ptr::null_mut(),
        };
        assert!(PJRT_Megascale_LogError(ptr::addr_of_mut!(log_err).cast()).is_null());

        for ms_del_ptr in [ms_cfg0, ms_cfg1, ms_cfg2, ms_cfg3, ms_cfg4, ptr::null_mut()] {
            let mut del_cfg = PJRT_Megascale_DeleteMultiSliceConfig_Args {
                struct_size: size_of::<PJRT_Megascale_DeleteMultiSliceConfig_Args>(),
                extension_start: ptr::null_mut(),
                config: ms_del_ptr,
            };
            assert!(
                PJRT_Megascale_DeleteMultiSliceConfig(ptr::addr_of_mut!(del_cfg).cast()).is_null()
            );
        }
        let mut del_bad_cfg = PJRT_Megascale_DeleteMultiSliceConfig_Args {
            struct_size: size_of::<PJRT_Megascale_DeleteMultiSliceConfig_Args>(),
            extension_start: ptr::null_mut(),
            config: ms_cfg1,
        };
        assert_and_free_pjrt_error(
            PJRT_Megascale_DeleteMultiSliceConfig(ptr::addr_of_mut!(del_bad_cfg).cast()),
            3,
        );

        for c_del in [ctx1, ptr::null_mut()] {
            let mut del_ctx = PJRT_Megascale_DeleteClientContext_Args {
                struct_size: size_of::<PJRT_Megascale_DeleteClientContext_Args>(),
                extension_start: ptr::null_mut(),
                context: c_del,
            };
            assert!(
                PJRT_Megascale_DeleteClientContext(ptr::addr_of_mut!(del_ctx).cast()).is_null()
            );
        }

        // --- PJRT_TpuTopology 32-slot lifecycle (with both valid `topo` and `null` fallback) ---
        for t_ptr in [topo, ptr::null()] {
            let mut sc = PJRT_TpuTopology_ScalarQuery_Args {
                struct_size: size_of::<PJRT_TpuTopology_ScalarQuery_Args>(),
                extension_start: ptr::null_mut(),
                topology: t_ptr,
                out_value: 7,
            };
            assert!(PJRT_TpuTopology_Subslice(ptr::addr_of_mut!(sc).cast()).is_null());
            sc.topology = t_ptr;
            assert!(PJRT_TpuTopology_ReplaceHostBounds(ptr::addr_of_mut!(sc).cast()).is_null());
            sc.topology = t_ptr;
            sc.out_value = 7;
            assert!(
                PJRT_TpuTopology_SubsliceDeviceIdFromFullDeviceId(ptr::addr_of_mut!(sc).cast())
                    .is_null()
            );

            let mut hli = PJRT_TpuTopology_ScalarQuery_Args {
                struct_size: size_of::<PJRT_TpuTopology_ScalarQuery_Args>(),
                extension_start: ptr::null_mut(),
                topology: t_ptr,
                out_value: 0,
            };
            assert!(
                PJRT_TpuTopology_HasLimitedIciConnectivity(ptr::addr_of_mut!(hli).cast()).is_null()
            );
            assert!(
                PJRT_TpuTopology_IsEnhancedBarrierEnabled(ptr::addr_of_mut!(hli).cast()).is_null()
            );
            assert!(
                PJRT_TpuTopology_IsReachableOverLimitedIci(ptr::addr_of_mut!(hli).cast()).is_null()
            );
            assert!(PJRT_TpuTopology_IsSubsliceTopology(ptr::addr_of_mut!(hli).cast()).is_null());

            let mut pc = PJRT_TpuTopology_ProcessCount_Args {
                struct_size: size_of::<PJRT_TpuTopology_ProcessCount_Args>(),
                extension_start: ptr::null_mut(),
                topology: t_ptr,
                process_count: 0,
            };
            assert!(PJRT_TpuTopology_ProcessCount(ptr::addr_of_mut!(pc).cast()).is_null());

            let mut cpp = PJRT_TpuTopology_ChipsPerProcess_Args {
                struct_size: size_of::<PJRT_TpuTopology_ChipsPerProcess_Args>(),
                extension_start: ptr::null_mut(),
                topology: t_ptr,
                chips_per_process: 0,
            };
            assert!(PJRT_TpuTopology_ChipsPerProcess(ptr::addr_of_mut!(cpp).cast()).is_null());

            let mut ccpc = PJRT_TpuTopology_CoreCountPerChip_Args {
                struct_size: size_of::<PJRT_TpuTopology_CoreCountPerChip_Args>(),
                extension_start: ptr::null_mut(),
                topology: t_ptr,
                core_count_per_chip: 0,
            };
            assert!(PJRT_TpuTopology_CoreCountPerChip(ptr::addr_of_mut!(ccpc).cast()).is_null());

            let mut cc = PJRT_TpuTopology_ChipCount_Args {
                struct_size: size_of::<PJRT_TpuTopology_ChipCount_Args>(),
                extension_start: ptr::null_mut(),
                topology: t_ptr,
                chip_count: 0,
            };
            assert!(PJRT_TpuTopology_ChipCount(ptr::addr_of_mut!(cc).cast()).is_null());

            let mut corec = PJRT_TpuTopology_CoreCount_Args {
                struct_size: size_of::<PJRT_TpuTopology_CoreCount_Args>(),
                extension_start: ptr::null_mut(),
                topology: t_ptr,
                core_count: 0,
            };
            assert!(PJRT_TpuTopology_CoreCount(ptr::addr_of_mut!(corec).cast()).is_null());

            let mut ldpp = PJRT_TpuTopology_LogiDeviceCountPerProcess_Args {
                struct_size: size_of::<PJRT_TpuTopology_LogiDeviceCountPerProcess_Args>(),
                extension_start: ptr::null_mut(),
                topology: t_ptr,
                logi_device_count_per_process: 0,
            };
            assert!(
                PJRT_TpuTopology_LogiDeviceCountPerProcess(ptr::addr_of_mut!(ldpp).cast())
                    .is_null()
            );

            let mut ldc = PJRT_TpuTopology_LogiDeviceCount_Args {
                struct_size: size_of::<PJRT_TpuTopology_LogiDeviceCount_Args>(),
                extension_start: ptr::null_mut(),
                topology: t_ptr,
                logi_device_count: 0,
            };
            assert!(PJRT_TpuTopology_LogiDeviceCount(ptr::addr_of_mut!(ldc).cast()).is_null());

            let mut ldpc = PJRT_TpuTopology_LogiDeviceCountPerChip_Args {
                struct_size: size_of::<PJRT_TpuTopology_LogiDeviceCountPerChip_Args>(),
                extension_start: ptr::null_mut(),
                topology: t_ptr,
                logi_device_count_per_chip: 0,
            };
            assert!(
                PJRT_TpuTopology_LogiDeviceCountPerChip(ptr::addr_of_mut!(ldpc).cast()).is_null()
            );

            let mut ccpp = PJRT_TpuTopology_CoreCountPerProcess_Args {
                struct_size: size_of::<PJRT_TpuTopology_CoreCountPerProcess_Args>(),
                extension_start: ptr::null_mut(),
                topology: t_ptr,
                core_count_per_process: 0,
            };
            assert!(PJRT_TpuTopology_CoreCountPerProcess(ptr::addr_of_mut!(ccpp).cast()).is_null());

            let mut coords_buf = [0_i32; 3];
            for c_out in [coords_buf.as_mut_ptr(), ptr::null_mut()] {
                let mut pb = PJRT_TpuTopology_ProcessBounds_Args {
                    struct_size: size_of::<PJRT_TpuTopology_ProcessBounds_Args>(),
                    extension_start: ptr::null_mut(),
                    topology: t_ptr,
                    coords_out: c_out,
                    num_coords: 0,
                };
                assert!(PJRT_TpuTopology_ProcessBounds(ptr::addr_of_mut!(pb).cast()).is_null());
                assert!(
                    PJRT_TpuTopology_ChipsPerProcessBounds(ptr::addr_of_mut!(pb).cast()).is_null()
                );
                assert!(PJRT_TpuTopology_ChipBounds(ptr::addr_of_mut!(pb).cast()).is_null());

                let mut pcfi = PJRT_TpuTopology_ProcessCoordFromId_Args {
                    struct_size: size_of::<PJRT_TpuTopology_ProcessCoordFromId_Args>(),
                    extension_start: ptr::null_mut(),
                    topology: t_ptr,
                    process_id: 0,
                    coords_out: c_out,
                    num_coords: 0,
                };
                assert!(
                    PJRT_TpuTopology_ProcessCoordFromId(ptr::addr_of_mut!(pcfi).cast()).is_null()
                );

                for dev_id in [0_usize, 999] {
                    let mut cc_ld = PJRT_TpuTopology_ChipCoordAndIdxForLogiDevice_Args {
                        struct_size: size_of::<PJRT_TpuTopology_ChipCoordAndIdxForLogiDevice_Args>(
                        ),
                        extension_start: ptr::null_mut(),
                        topology: t_ptr,
                        device_id: dev_id,
                        coords_out: c_out,
                        core_idx_out: 0,
                    };
                    assert!(
                        PJRT_TpuTopology_ChipCoordAndIdxForLogiDevice(
                            ptr::addr_of_mut!(cc_ld).cast()
                        )
                        .is_null()
                    );
                }
            }

            let in_coords = [1_i32, 0, 0];
            for c_in in [in_coords.as_ptr(), ptr::null()] {
                let mut cifc = PJRT_TpuTopology_ChipIdFromCoord_Args {
                    struct_size: size_of::<PJRT_TpuTopology_ChipIdFromCoord_Args>(),
                    extension_start: ptr::null_mut(),
                    topology: t_ptr,
                    coords: c_in,
                    chip_id_out: 0,
                    idx_on_proc_out: 0,
                };
                assert!(PJRT_TpuTopology_ChipIdFromCoord(ptr::addr_of_mut!(cifc).cast()).is_null());

                let mut ldfc = PJRT_TpuTopology_LogiDeviceIdFromChipCoordAndIdx_Args {
                    struct_size: size_of::<PJRT_TpuTopology_LogiDeviceIdFromChipCoordAndIdx_Args>(),
                    extension_start: ptr::null_mut(),
                    topology: t_ptr,
                    coords: c_in,
                    core_idx: 1,
                    device_id_out: 0,
                };
                assert!(
                    PJRT_TpuTopology_LogiDeviceIdFromChipCoordAndIdx(
                        ptr::addr_of_mut!(ldfc).cast()
                    )
                    .is_null()
                );
            }

            let mut pfc = PJRT_TpuTopology_ProcIdAndIdxOnProcForChip_Args {
                struct_size: size_of::<PJRT_TpuTopology_ProcIdAndIdxOnProcForChip_Args>(),
                extension_start: ptr::null_mut(),
                topology: t_ptr,
                chip_id: 1,
                out_proc_id: 0,
                out_idx_on_proc: 0,
            };
            assert!(
                PJRT_TpuTopology_ProcIdAndIdxOnProcForChip(ptr::addr_of_mut!(pfc).cast()).is_null()
            );

            let mut pfld = PJRT_TpuTopology_ProcIdAndIdxOnProcForLogiDevice_Args {
                struct_size: size_of::<PJRT_TpuTopology_ProcIdAndIdxOnProcForLogiDevice_Args>(),
                extension_start: ptr::null_mut(),
                topology: t_ptr,
                device_id: 1,
                out_proc_id: 0,
                out_idx_on_proc: 0,
            };
            assert!(
                PJRT_TpuTopology_ProcIdAndIdxOnProcForLogiDevice(ptr::addr_of_mut!(pfld).cast())
                    .is_null()
            );

            let mut ids_buf = [0_i32; 16];
            for ids_ptr in [ids_buf.as_mut_ptr(), ptr::null_mut()] {
                let mut pids = PJRT_TpuTopology_ProcessIds_Args {
                    struct_size: size_of::<PJRT_TpuTopology_ProcessIds_Args>(),
                    extension_start: ptr::null_mut(),
                    topology: t_ptr,
                    process_ids_out: ids_ptr,
                };
                assert!(PJRT_TpuTopology_ProcessIds(ptr::addr_of_mut!(pids).cast()).is_null());

                let mut dids = PJRT_TpuTopology_LogiDeviceIdsOnProcess_Args {
                    struct_size: size_of::<PJRT_TpuTopology_LogiDeviceIdsOnProcess_Args>(),
                    extension_start: ptr::null_mut(),
                    topology: t_ptr,
                    device_ids_out: ids_ptr,
                };
                assert!(
                    PJRT_TpuTopology_LogiDeviceIdsOnProcess(ptr::addr_of_mut!(dids).cast())
                        .is_null()
                );
            }

            let mut scfg = PJRT_TpuTopology_SliceConfig {
                name: ptr::null(),
                name_len: 0,
                dimensions: [0; 4],
                wraps: [false; 4],
                num_dimensions: 0,
                twist: false,
                pad: [0; 7],
            };
            for sc_ptr in [ptr::addr_of_mut!(scfg), ptr::null_mut()] {
                let mut gsc = PJRT_TpuTopology_GetSliceConfig_Args {
                    struct_size: size_of::<PJRT_TpuTopology_GetSliceConfig_Args>(),
                    extension_start: ptr::null_mut(),
                    topology: t_ptr,
                    slice_config_out: sc_ptr,
                };
                assert!(PJRT_TpuTopology_GetSliceConfig(ptr::addr_of_mut!(gsc).cast()).is_null());
                let mut gscs = PJRT_TpuTopology_GetSliceConfigs_Args {
                    struct_size: size_of::<PJRT_TpuTopology_GetSliceConfigs_Args>(),
                    extension_start: ptr::null_mut(),
                    topology: t_ptr,
                    slice_configs_out: sc_ptr,
                };
                assert!(PJRT_TpuTopology_GetSliceConfigs(ptr::addr_of_mut!(gscs).cast()).is_null());
            }

            let mut dpc = PJRT_TpuTopology_GetDefaultPlatformConfig_Args {
                struct_size: size_of::<PJRT_TpuTopology_GetDefaultPlatformConfig_Args>(),
                extension_start: ptr::null_mut(),
                topology: t_ptr,
                platform_config: 0,
            };
            assert!(
                PJRT_TpuTopology_GetDefaultPlatformConfig(ptr::addr_of_mut!(dpc).cast()).is_null()
            );

            let mut grs = PJRT_TpuTopology_GetRoutingStrategy_Args {
                struct_size: size_of::<PJRT_TpuTopology_GetRoutingStrategy_Args>(),
                extension_start: ptr::null_mut(),
                topology: t_ptr,
                routing_strategy: 99,
            };
            assert!(PJRT_TpuTopology_GetRoutingStrategy(ptr::addr_of_mut!(grs).cast()).is_null());

            let dev_list = [0_i32, 1];
            let sub_dims = [1_i32, 1, 1];
            let mut origin_out = [0_i32; 3];
            let mut csub = PJRT_TpuTopology_ComputeSubsliceForDevices_Args {
                struct_size: size_of::<PJRT_TpuTopology_ComputeSubsliceForDevices_Args>(),
                extension_start: ptr::null_mut(),
                topology: t_ptr,
                subslice_dims: sub_dims.as_ptr(),
                num_subslice_dims: sub_dims.len(),
                device_ids: dev_list.as_ptr(),
                num_devices: dev_list.len(),
                subslice_origin_out: origin_out.as_mut_ptr(),
            };
            assert!(
                PJRT_TpuTopology_ComputeSubsliceForDevices(ptr::addr_of_mut!(csub).cast())
                    .is_null()
            );
            csub.device_ids = ptr::null();
            csub.num_devices = 0;
            csub.subslice_dims = ptr::null();
            csub.num_subslice_dims = 0;
            csub.subslice_origin_out = ptr::null_mut();
            assert!(
                PJRT_TpuTopology_ComputeSubsliceForDevices(ptr::addr_of_mut!(csub).cast())
                    .is_null()
            );
        }

        let mut topo_del = PJRT_TopologyDescription_Destroy_Args {
            struct_size: size_of::<PJRT_TopologyDescription_Destroy_Args>(),
            extension_start: ptr::null_mut(),
            topology: topo.cast_mut(),
        };
        assert!(PJRT_TopologyDescription_Destroy(ptr::addr_of_mut!(topo_del).cast()).is_null());
        let mut cli_del = PJRT_Client_Destroy_Args {
            struct_size: size_of::<PJRT_Client_Destroy_Args>(),
            extension_start: ptr::null_mut(),
            client,
        };
        assert!(PJRT_Client_Destroy(ptr::addr_of_mut!(cli_del).cast()).is_null());
    }
}
