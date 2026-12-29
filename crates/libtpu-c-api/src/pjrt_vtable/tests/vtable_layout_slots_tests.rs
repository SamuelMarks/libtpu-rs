//! Unit tests for `PJRT_Api` v0.120 1,144-byte vtable slot dispatch and struct-size checks.
#![allow(clippy::too_many_lines)]

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

#[test]
#[allow(clippy::too_many_lines)]
fn test_pjrt_vtable_slots_and_struct_size_validation() {
    let tup = abi_version_tuple();
    assert_eq!(tup.0, 0);
    assert_eq!(tup.1, 120);
    assert_eq!(crate::pjrt_types::select_min_struct_size(None, 120, 96), 96);
    assert_eq!(
        crate::pjrt_types::select_min_struct_size(Some("bad"), 120, 96),
        96
    );
    assert_eq!(
        crate::pjrt_types::select_min_struct_size(Some("120"), 120, 96),
        120
    );
    assert_eq!(
        crate::pjrt_types::select_min_struct_size(Some("119"), 120, 96),
        120
    );
    assert_eq!(
        crate::pjrt_types::select_min_struct_size(Some("117"), 120, 96),
        96
    );
    assert_eq!(
        crate::pjrt_types::select_min_struct_size(Some("54"), 120, 96),
        96
    );
    assert_eq!(
        build_negotiated_pjrt_api(54).pjrt_api_version.minor_version,
        54
    );
    assert_eq!(
        build_negotiated_pjrt_api(120)
            .pjrt_api_version
            .minor_version,
        120
    );
    assert_eq!(
        resolve_pjrt_api_for_env(None),
        ptr::addr_of!(GLOBAL_PJRT_API)
    );
    assert_eq!(
        resolve_pjrt_api_for_env(Some("invalid")),
        ptr::addr_of!(GLOBAL_PJRT_API)
    );
    assert_eq!(
        resolve_pjrt_api_for_env(Some("120")),
        ptr::addr_of!(GLOBAL_PJRT_API)
    );
    let neg_ptr_119 = resolve_pjrt_api_for_env(Some("119"));
    assert!(!neg_ptr_119.is_null());
    // SAFETY: `neg_ptr_119` points to a leaked `'static PJRT_Api` instance.
    unsafe {
        assert_eq!((*neg_ptr_119).pjrt_api_version.minor_version, 119);
    }
    let neg_ptr_54 = resolve_pjrt_api_for_env(Some("54"));
    let neg_ptr_89 = resolve_pjrt_api_for_env(Some("89"));
    let neg_ptr_54_again = resolve_pjrt_api_for_env(Some("54"));
    let neg_ptr_clamped = resolve_pjrt_api_for_env(Some("999"));
    assert!(!neg_ptr_54.is_null());
    assert!(!neg_ptr_89.is_null());
    assert_eq!(neg_ptr_54, neg_ptr_54_again);
    assert_ne!(neg_ptr_54, neg_ptr_89);
    // SAFETY: `neg_ptr_54`, `neg_ptr_89`, and `neg_ptr_clamped` point to leaked `'static PJRT_Api` instances.
    unsafe {
        assert_eq!((*neg_ptr_54).pjrt_api_version.minor_version, 54);
        assert_eq!((*neg_ptr_89).pjrt_api_version.minor_version, 89);
        assert_eq!((*neg_ptr_clamped).pjrt_api_version.minor_version, 256);
    }
    let cstr_with_nul = to_c_string("a\0b");
    assert_eq!(cstr_with_nul.as_bytes(), b"ab");

    let api_ptr = GetPjrtApi();
    assert!(!api_ptr.is_null());
    // SAFETY: `api_ptr` points to `GLOBAL_PJRT_API`.
    let api = unsafe { *api_ptr };
    assert_eq!(api.struct_size, 1144);
    assert_eq!(api.pjrt_api_version.struct_size, 24);
    assert_eq!(api.pjrt_api_version.major_version, 0);
    assert_eq!(api.pjrt_api_version.minor_version, 120);
    assert!(!api.extension_start.is_null());
    assert_ne!(format!("{:?}", api.pjrt_api_version), "");

    let mut count = 0;
    let mut curr = api.extension_start;
    while !curr.is_null() {
        count += 1;
        // SAFETY: Static extension chain.
        let ext = unsafe { *curr };
        assert_ne!(format!("{ext:?}"), "");
        curr = ext.next;
    }
    assert_eq!(count, 18);

    let ev = PJRT_Event {
        inner: PjrtCoreEvent::ready_ok(),
    };
    let ctx = PJRT_ExecuteContext { context_id: 1 };
    let stm = PJRT_CopyToDeviceStream {
        inner: PjrtCoreCopyToDeviceStream::new(256, 128),
    };
    let sdk_cli = LibtpuSdk_Client {
        inner: LibtpuSdkCoreClient::new(),
        host_names: Vec::new(),
        coords_entries: Vec::new(),
        metric_names: Vec::new(),
        metrics: Vec::new(),
        c_debug_callbacks: parking_lot::Mutex::new(std::collections::BTreeMap::new()),
    };
    assert_ne!(format!("{ev:?}{ctx:?}{stm:?}{sdk_cli:?}"), "");

    // SAFETY: Layer 1 (Negative / Error Contract Tests) & Layer 2 (Positive / Real-Handle Lifecycle Tests).
    unsafe {
        let assert_pjrt_err_code = |err_ptr: *mut PJRT_Error, expected_code: i32| {
            assert!(!err_ptr.is_null());
            let mut code_args = crate::pjrt_types::PJRT_Error_GetCode_Args {
                struct_size: size_of::<crate::pjrt_types::PJRT_Error_GetCode_Args>(),
                extension_start: ptr::null_mut(),
                error: err_ptr,
                code: 0,
            };
            assert!((api.pjrt_error_get_code)(ptr::addr_of_mut!(code_args).cast()).is_null());
            assert_eq!(code_args.code, expected_code);
            let mut msg_args = crate::pjrt_types::PJRT_Error_Message_Args {
                struct_size: size_of::<crate::pjrt_types::PJRT_Error_Message_Args>(),
                extension_start: ptr::null_mut(),
                error: err_ptr,
                message: ptr::null(),
                message_size: 0,
            };
            (api.pjrt_error_message)(ptr::addr_of_mut!(msg_args).cast());
            assert!(!msg_args.message.is_null() && msg_args.message_size > 0);
            let mut del_err = crate::pjrt_types::PJRT_Error_Destroy_Args {
                struct_size: size_of::<crate::pjrt_types::PJRT_Error_Destroy_Args>(),
                extension_start: ptr::null_mut(),
                error: err_ptr,
            };
            (api.pjrt_error_destroy)(ptr::addr_of_mut!(del_err).cast());
        };

        // Layer 1: Null args, undersized struct_size, null handles, and out-of-range device IDs
        assert_pjrt_err_code((api.pjrt_client_create)(ptr::null_mut()), 3);
        let mut undersized = [8_usize; 16];
        for strict_fn in [
            api.pjrt_client_buffer_from_host_buffer,
            api.pjrt_loaded_executable_execute,
            api.pjrt_buffer_to_host_buffer,
            api.pjrt_buffer_dimensions,
            api.pjrt_buffer_element_type,
            api.pjrt_buffer_on_device_size_in_bytes,
            api.pjrt_buffer_destroy,
            api.pjrt_loaded_executable_destroy,
        ] {
            assert_pjrt_err_code(strict_fn(undersized.as_mut_ptr().cast()), 3);
        }
        let mut null_unsafe_ptr = crate::pjrt_types::PJRT_Buffer_UnsafePointer_Args {
            struct_size: size_of::<crate::pjrt_types::PJRT_Buffer_UnsafePointer_Args>(),
            extension_start: ptr::null_mut(),
            buffer: ptr::null_mut(),
            buffer_pointer: 0,
        };
        assert_pjrt_err_code(
            (api.pjrt_buffer_unsafe_pointer)(ptr::addr_of_mut!(null_unsafe_ptr).cast()),
            3,
        );
        let mut null_opaque_ptr =
            crate::pjrt_types::PJRT_Buffer_OpaqueDeviceMemoryDataPointer_Args {
                struct_size: size_of::<
                    crate::pjrt_types::PJRT_Buffer_OpaqueDeviceMemoryDataPointer_Args,
                >(),
                extension_start: ptr::null_mut(),
                buffer: ptr::null_mut(),
                device_memory_ptr: ptr::null_mut(),
            };
        assert_pjrt_err_code(
            (api.pjrt_buffer_opaque_device_memory_data_pointer)(
                ptr::addr_of_mut!(null_opaque_ptr).cast(),
            ),
            3,
        );
        let mut null_dma = crate::pjrt_types::PJRT_Client_DmaMap_Args {
            struct_size: size_of::<crate::pjrt_types::PJRT_Client_DmaMap_Args>(),
            extension_start: ptr::null_mut(),
            client: ptr::null_mut(),
            data: ptr::null(),
            size: 4096,
        };
        assert_pjrt_err_code(
            (api.pjrt_client_dma_map)(ptr::addr_of_mut!(null_dma).cast()),
            3,
        );

        let mut zero_sz: usize = 0;
        assert_pjrt_err_code(PJRT_CheckMatchingStructSizes(ptr::null_mut()), 3);
        assert_pjrt_err_code(
            PJRT_CheckMatchingStructSizes(ptr::addr_of_mut!(zero_sz).cast()),
            3,
        );
        let mut init_args = PJRT_Plugin_Initialize_Args {
            struct_size: 16,
            extension_start: ptr::null_mut(),
        };
        assert!((api.pjrt_plugin_initialize)(ptr::addr_of_mut!(init_args).cast()).is_null());
        assert!(PJRT_CheckMatchingStructSizes(ptr::addr_of_mut!(init_args).cast()).is_null());
        pjrt_serialized_noop_deleter(ptr::null_mut());
        assert!(pjrt_slot_dispatch_count() > 0);

        // Layer 2: Real-handle TopologyDescription, Client, Device, Memory, Buffer, Event, Executable & Execute
        let mut topo_create = crate::pjrt_types::PJRT_TopologyDescription_Create_Args {
            struct_size: size_of::<crate::pjrt_types::PJRT_TopologyDescription_Create_Args>(),
            extension_start: ptr::null_mut(),
            topology_name: c"tpu".as_ptr(),
            topology_name_size: 3,
            create_options: ptr::null(),
            num_options: 0,
            topology: ptr::null_mut(),
        };
        assert!(
            (api.pjrt_topology_description_create)(ptr::addr_of_mut!(topo_create).cast()).is_null()
        );
        let topo_handle: *mut PJRT_TopologyDescription = topo_create.topology;
        assert!(!topo_handle.is_null());
        let mut topo_ser = crate::pjrt_types::PJRT_TopologyDescription_Serialize_Args {
            struct_size: size_of::<crate::pjrt_types::PJRT_TopologyDescription_Serialize_Args>(),
            extension_start: ptr::null_mut(),
            topology: topo_handle,
            serialized_bytes: ptr::null(),
            serialized_bytes_size: 0,
            serialized_topology: ptr::null_mut(),
            serialized_topology_deleter: None,
        };
        assert!(
            (api.pjrt_topology_description_serialize)(ptr::addr_of_mut!(topo_ser).cast()).is_null()
        );
        assert!(topo_ser.serialized_bytes_size > 0);
        pjrt_serialized_artifact_deleter(topo_ser.serialized_topology.cast());
        let mut topo_del = crate::pjrt_types::PJRT_TopologyDescription_Destroy_Args {
            struct_size: size_of::<crate::pjrt_types::PJRT_TopologyDescription_Destroy_Args>(),
            extension_start: ptr::null_mut(),
            topology: topo_handle,
        };
        assert!(
            (api.pjrt_topology_description_destroy)(ptr::addr_of_mut!(topo_del).cast()).is_null()
        );

        let mut cli_create = crate::pjrt_types::PJRT_Client_Create_Args {
            struct_size: size_of::<crate::pjrt_types::PJRT_Client_Create_Args>(),
            extension_start: ptr::null_mut(),
            create_options: ptr::null(),
            num_options: 0,
            kv_get_callback: ptr::null(),
            kv_get_user_arg: ptr::null_mut(),
            kv_put_callback: None,
            kv_put_user_arg: ptr::null_mut(),
            kv_try_get_callback: ptr::null(),
            kv_try_get_user_arg: ptr::null_mut(),
            client: ptr::null_mut(),
        };
        assert!((api.pjrt_client_create)(ptr::addr_of_mut!(cli_create).cast()).is_null());
        let client = cli_create.client;
        assert!(!client.is_null());

        // Out-of-range device lookup returns NotFound (5)
        let mut bad_lookup = crate::pjrt_types::PJRT_Client_LookupDevice_Args {
            struct_size: size_of::<crate::pjrt_types::PJRT_Client_LookupDevice_Args>(),
            extension_start: ptr::null_mut(),
            client,
            id: 9999,
            pad: 0,
            device: ptr::null_mut(),
        };
        assert_pjrt_err_code(
            (api.pjrt_client_lookup_device)(ptr::addr_of_mut!(bad_lookup).cast()),
            5,
        );

        let mut cli_devs = crate::pjrt_types::PJRT_Client_Devices_Args {
            struct_size: size_of::<crate::pjrt_types::PJRT_Client_Devices_Args>(),
            extension_start: ptr::null_mut(),
            client,
            devices: ptr::null(),
            num_devices: 0,
        };
        assert!((api.pjrt_client_devices)(ptr::addr_of_mut!(cli_devs).cast()).is_null());
        assert!(cli_devs.num_devices >= 1);
        let dev0 = *cli_devs.devices;

        let mut dev_mem = crate::pjrt_types::PJRT_Device_DefaultMemory_Args {
            struct_size: size_of::<crate::pjrt_types::PJRT_Device_DefaultMemory_Args>(),
            extension_start: ptr::null_mut(),
            device: dev0,
            memory: ptr::null_mut(),
        };
        assert!((api.pjrt_device_default_memory)(ptr::addr_of_mut!(dev_mem).cast()).is_null());
        assert!(!dev_mem.memory.is_null());

        // Real Event & ExecuteContext lifecycle
        let mut ev_create = crate::pjrt_types::PJRT_Event_Create_Args {
            struct_size: size_of::<crate::pjrt_types::PJRT_Event_Create_Args>(),
            extension_start: ptr::null_mut(),
            event: ptr::null_mut(),
        };
        assert!((api.pjrt_event_create)(ptr::addr_of_mut!(ev_create).cast()).is_null());
        let mut ev_set = crate::pjrt_types::PJRT_Event_Set_Args {
            struct_size: size_of::<crate::pjrt_types::PJRT_Event_Set_Args>(),
            extension_start: ptr::null_mut(),
            event: ev_create.event,
            error_code: 0,
            pad: 0,
            error_message: ptr::null(),
            error_message_size: 0,
        };
        assert!((api.pjrt_event_set)(ptr::addr_of_mut!(ev_set).cast()).is_null());
        let mut ev_ready = crate::pjrt_types::PJRT_Event_IsReady_Args {
            struct_size: size_of::<crate::pjrt_types::PJRT_Event_IsReady_Args>(),
            extension_start: ptr::null_mut(),
            event: ev_create.event,
            is_ready: false,
            pad: [0; 7],
        };
        assert!((api.pjrt_event_is_ready)(ptr::addr_of_mut!(ev_ready).cast()).is_null());
        assert!(ev_ready.is_ready);
        let mut ev_del0 = crate::pjrt_types::PJRT_Event_Destroy_Args {
            struct_size: size_of::<crate::pjrt_types::PJRT_Event_Destroy_Args>(),
            extension_start: ptr::null_mut(),
            event: ev_create.event,
        };
        assert!((api.pjrt_event_destroy)(ptr::addr_of_mut!(ev_del0).cast()).is_null());

        let mut ctx_create = crate::pjrt_types::PJRT_ExecuteContext_Create_Args {
            struct_size: size_of::<crate::pjrt_types::PJRT_ExecuteContext_Create_Args>(),
            extension_start: ptr::null_mut(),
            context: ptr::null_mut(),
        };
        assert!((api.pjrt_execute_context_create)(ptr::addr_of_mut!(ctx_create).cast()).is_null());
        let mut ctx_del = crate::pjrt_types::PJRT_ExecuteContext_Destroy_Args {
            struct_size: size_of::<crate::pjrt_types::PJRT_ExecuteContext_Destroy_Args>(),
            extension_start: ptr::null_mut(),
            context: ctx_create.context,
        };
        assert!((api.pjrt_execute_context_destroy)(ptr::addr_of_mut!(ctx_del).cast()).is_null());

        // Real H2D -> Compile -> Execute -> D2H numerical check through vtable slots
        let lhs_vals = [10.0_f32, 20.0, 30.0, 40.0];
        let rhs_vals = [1.0_f32, 2.0, 3.0, 4.0];
        let dims = [4_i64];
        let make_buf = |vals: &[f32; 4]| -> *mut crate::pjrt_types::PJRT_Buffer {
            let mut h2d = crate::pjrt_types::PJRT_Client_BufferFromHostBuffer_Args {
                struct_size: size_of::<crate::pjrt_types::PJRT_Client_BufferFromHostBuffer_Args>(),
                extension_start: ptr::null_mut(),
                client,
                data: vals.as_ptr().cast(),
                element_type: 11,
                pad0: 0,
                dims: dims.as_ptr(),
                num_dims: 1,
                byte_strides: ptr::null(),
                num_byte_strides: 0,
                host_buffer_semantics: 0,
                pad1: 0,
                device: dev0,
                memory: dev_mem.memory,
                device_layout: ptr::null(),
                done_with_host_buffer: ptr::null_mut(),
                out_buffer: ptr::null_mut(),
            };
            assert!(
                (api.pjrt_client_buffer_from_host_buffer)(ptr::addr_of_mut!(h2d).cast()).is_null()
            );
            let mut ev_del = crate::pjrt_types::PJRT_Event_Destroy_Args {
                struct_size: size_of::<crate::pjrt_types::PJRT_Event_Destroy_Args>(),
                extension_start: ptr::null_mut(),
                event: h2d.done_with_host_buffer,
            };
            assert!((api.pjrt_event_destroy)(ptr::addr_of_mut!(ev_del).cast()).is_null());
            h2d.out_buffer
        };
        let buf_lhs = make_buf(&lhs_vals);
        let buf_rhs = make_buf(&rhs_vals);

        let mut uptr_args = crate::pjrt_types::PJRT_Buffer_UnsafePointer_Args {
            struct_size: size_of::<crate::pjrt_types::PJRT_Buffer_UnsafePointer_Args>(),
            extension_start: ptr::null_mut(),
            buffer: buf_lhs,
            buffer_pointer: 0,
        };
        assert!((api.pjrt_buffer_unsafe_pointer)(ptr::addr_of_mut!(uptr_args).cast()).is_null());
        assert!(uptr_args.buffer_pointer > 0);

        let mlir_src = b"module @vtable_add { func.func @main(%arg0: tensor<4xf32>, %arg1: tensor<4xf32>) -> tensor<4xf32> { %0 = stablehlo.add %arg0, %arg1 : tensor<4xf32> return %0 : tensor<4xf32> } }";
        let mut prog = crate::pjrt_types::PJRT_Program {
            struct_size: size_of::<crate::pjrt_types::PJRT_Program>(),
            extension_start: ptr::null_mut(),
            code: mlir_src.as_ptr().cast(),
            code_size: mlir_src.len(),
            format: c"mlir".as_ptr(),
            format_size: 4,
        };
        let mut comp_args = crate::pjrt_types::PJRT_Client_Compile_Args {
            struct_size: size_of::<crate::pjrt_types::PJRT_Client_Compile_Args>(),
            extension_start: ptr::null_mut(),
            client,
            program: ptr::addr_of_mut!(prog),
            compile_options: ptr::null(),
            compile_options_size: 0,
            executable: ptr::null_mut(),
        };
        assert!((api.pjrt_client_compile)(ptr::addr_of_mut!(comp_args).cast()).is_null());
        let loaded_exec = comp_args.executable;
        assert!(!loaded_exec.is_null());

        let arg_row: [*const crate::pjrt_types::PJRT_Buffer; 2] =
            [buf_lhs.cast_const(), buf_rhs.cast_const()];
        let arg_lists = [arg_row.as_ptr()];
        let mut out_buf: *mut crate::pjrt_types::PJRT_Buffer = ptr::null_mut();
        let mut out_lists = [ptr::addr_of_mut!(out_buf)];
        let mut exec_opts = crate::pjrt_types::PJRT_ExecuteOptions {
            struct_size: size_of::<crate::pjrt_types::PJRT_ExecuteOptions>(),
            extension_start: ptr::null_mut(),
            send_callbacks: ptr::null_mut(),
            recv_callbacks: ptr::null_mut(),
            num_send_ops: 0,
            num_recv_ops: 0,
            launch_id: 1,
            pad: 0,
            non_donatable_input_indices: ptr::null(),
            num_non_donatable_input_indices: 0,
            context: ptr::null_mut(),
        };
        let mut exec_args = crate::pjrt_types::PJRT_LoadedExecutable_Execute_Args {
            struct_size: size_of::<crate::pjrt_types::PJRT_LoadedExecutable_Execute_Args>(),
            extension_start: ptr::null_mut(),
            executable: loaded_exec,
            options: ptr::addr_of_mut!(exec_opts),
            argument_lists: arg_lists.as_ptr(),
            num_devices: 1,
            num_args: 2,
            output_lists: out_lists.as_mut_ptr(),
            device_complete_events: ptr::null_mut(),
            execute_device: dev0,
        };
        assert!(
            (api.pjrt_loaded_executable_execute)(ptr::addr_of_mut!(exec_args).cast()).is_null()
        );
        assert!(!out_buf.is_null());

        let mut host_out = [0.0_f32; 4];
        let mut d2h = crate::pjrt_types::PJRT_Buffer_ToHostBuffer_Args {
            struct_size: size_of::<crate::pjrt_types::PJRT_Buffer_ToHostBuffer_Args>(),
            extension_start: ptr::null_mut(),
            src: out_buf,
            host_layout: ptr::null_mut(),
            dst: host_out.as_mut_ptr().cast(),
            dst_size: size_of_val(&host_out),
            event: ptr::null_mut(),
        };
        assert!((api.pjrt_buffer_to_host_buffer)(ptr::addr_of_mut!(d2h).cast()).is_null());
        let mut ev_del_d2h = crate::pjrt_types::PJRT_Event_Destroy_Args {
            struct_size: size_of::<crate::pjrt_types::PJRT_Event_Destroy_Args>(),
            extension_start: ptr::null_mut(),
            event: d2h.event,
        };
        assert!((api.pjrt_event_destroy)(ptr::addr_of_mut!(ev_del_d2h).cast()).is_null());
        assert_eq!(host_out, [11.0_f32, 22.0, 33.0, 44.0]);

        // Exercise remaining Layer 2 PJRT_Executable / PJRT_LoadedExecutable / PJRT_Client / Topology methods
        let mut get_ex = crate::pjrt_types::PJRT_LoadedExecutable_GetExecutable_Args {
            struct_size: size_of::<crate::pjrt_types::PJRT_LoadedExecutable_GetExecutable_Args>(),
            extension_start: ptr::null_mut(),
            loaded_executable: loaded_exec,
            executable: ptr::null_mut(),
        };
        assert!(
            (api.pjrt_loaded_executable_get_executable)(ptr::addr_of_mut!(get_ex).cast()).is_null()
        );
        let exec_ptr = get_ex.executable;

        let mut ex_co = crate::pjrt_types::PJRT_Executable_GetCompileOptions_Args {
            struct_size: size_of::<crate::pjrt_types::PJRT_Executable_GetCompileOptions_Args>(),
            extension_start: ptr::null_mut(),
            executable: exec_ptr,
            serialized_bytes: ptr::null(),
            serialized_bytes_size: 0,
            serialized_compile_options: ptr::null_mut(),
            serialized_compile_options_deleter: None,
        };
        assert!(
            (api.pjrt_executable_get_compile_options)(ptr::addr_of_mut!(ex_co).cast()).is_null()
        );
        pjrt_serialized_artifact_deleter(ex_co.serialized_compile_options);
        ex_co.executable = ptr::null_mut();
        assert!(
            (api.pjrt_executable_get_compile_options)(ptr::addr_of_mut!(ex_co).cast()).is_null()
        );
        pjrt_serialized_artifact_deleter(ex_co.serialized_compile_options);

        let mut ex_pmk = crate::pjrt_types::PJRT_Executable_ParameterMemoryKinds_Args {
            struct_size: size_of::<crate::pjrt_types::PJRT_Executable_ParameterMemoryKinds_Args>(),
            extension_start: ptr::null_mut(),
            executable: exec_ptr,
            num_parameters: 0,
            memory_kinds: ptr::null(),
            memory_kind_sizes: ptr::null(),
        };
        assert!(
            (api.pjrt_executable_parameter_memory_kinds)(ptr::addr_of_mut!(ex_pmk).cast())
                .is_null()
        );
        ex_pmk.executable = ptr::null_mut();
        assert!(
            (api.pjrt_executable_parameter_memory_kinds)(ptr::addr_of_mut!(ex_pmk).cast())
                .is_null()
        );

        let mut lex_fp = crate::pjrt_types::PJRT_LoadedExecutable_Fingerprint_Args {
            struct_size: size_of::<crate::pjrt_types::PJRT_LoadedExecutable_Fingerprint_Args>(),
            extension_start: ptr::null_mut(),
            executable: loaded_exec,
            executable_fingerprint: ptr::null(),
            executable_fingerprint_size: 0,
        };
        assert!(
            (api.pjrt_loaded_executable_fingerprint)(ptr::addr_of_mut!(lex_fp).cast()).is_null()
        );
        lex_fp.executable = ptr::null_mut();
        assert!(
            (api.pjrt_loaded_executable_fingerprint)(ptr::addr_of_mut!(lex_fp).cast()).is_null()
        );

        let mut lex_lids =
            crate::pjrt_types::PJRT_LoadedExecutable_AddressableDeviceLogicalIds_Args {
                struct_size: size_of::<
                    crate::pjrt_types::PJRT_LoadedExecutable_AddressableDeviceLogicalIds_Args,
                >(),
                extension_start: ptr::null_mut(),
                executable: loaded_exec,
                addressable_device_logical_ids: ptr::null(),
                num_addressable_device_logical_ids: 0,
            };
        assert!(
            (api.pjrt_loaded_executable_addressable_device_logical_ids)(
                ptr::addr_of_mut!(lex_lids).cast()
            )
            .is_null()
        );
        lex_lids.executable = ptr::null_mut();
        assert!(
            (api.pjrt_loaded_executable_addressable_device_logical_ids)(
                ptr::addr_of_mut!(lex_lids).cast()
            )
            .is_null()
        );

        let mut lex_da = crate::pjrt_types::PJRT_LoadedExecutable_GetDeviceAssignment_Args {
            struct_size: size_of::<crate::pjrt_types::PJRT_LoadedExecutable_GetDeviceAssignment_Args>(
            ),
            extension_start: ptr::null_mut(),
            executable: ptr::null_mut(),
            serialized_bytes: ptr::null(),
            serialized_bytes_size: 0,
            serialized_device_assignment: ptr::null_mut(),
            serialized_device_assignment_deleter: None,
        };
        assert!(
            (api.pjrt_loaded_executable_get_device_assignment)(ptr::addr_of_mut!(lex_da).cast())
                .is_null()
        );
        pjrt_serialized_artifact_deleter(lex_da.serialized_device_assignment);

        let mut ex_del = crate::pjrt_types::PJRT_Executable_Destroy_Args {
            struct_size: size_of::<crate::pjrt_types::PJRT_Executable_Destroy_Args>(),
            extension_start: ptr::null_mut(),
            executable: exec_ptr,
        };
        assert!((api.pjrt_executable_destroy)(ptr::addr_of_mut!(ex_del).cast()).is_null());

        // DMA Map / Unmap error & success branches
        let mut dma_null = crate::pjrt_types::PJRT_Client_DmaMap_Args {
            struct_size: size_of::<crate::pjrt_types::PJRT_Client_DmaMap_Args>(),
            extension_start: ptr::null_mut(),
            client,
            data: ptr::null(),
            size: 4096,
        };
        assert_pjrt_err_code(
            (api.pjrt_client_dma_map)(ptr::addr_of_mut!(dma_null).cast()),
            3,
        );
        let mut dma_unmap_null = crate::pjrt_types::PJRT_Client_DmaUnmap_Args {
            struct_size: size_of::<crate::pjrt_types::PJRT_Client_DmaUnmap_Args>(),
            extension_start: ptr::null_mut(),
            client,
            data: ptr::null(),
        };
        assert_pjrt_err_code(
            (api.pjrt_client_dma_unmap)(ptr::addr_of_mut!(dma_unmap_null).cast()),
            3,
        );
        let mut dma_unmap_null_cli = crate::pjrt_types::PJRT_Client_DmaUnmap_Args {
            struct_size: size_of::<crate::pjrt_types::PJRT_Client_DmaUnmap_Args>(),
            extension_start: ptr::null_mut(),
            client: ptr::null_mut(),
            data: host_out.as_ptr().cast(),
        };
        assert_pjrt_err_code(
            (api.pjrt_client_dma_unmap)(ptr::addr_of_mut!(dma_unmap_null_cli).cast()),
            3,
        );

        // ErrorBuffer with null message & CreateUninitializedBuffer
        let mut err_buf_null_msg = crate::pjrt_types::PJRT_Client_CreateErrorBuffer_Args {
            struct_size: size_of::<crate::pjrt_types::PJRT_Client_CreateErrorBuffer_Args>(),
            extension_start: ptr::null_mut(),
            client,
            error_code: 3,
            reserved: 0,
            error_message: ptr::null(),
            error_message_size: 0,
            dims: dims.as_ptr(),
            num_dims: 1,
            element_type: 11,
            reserved1: 0,
            layout: ptr::null(),
            device: dev0,
            memory: ptr::null_mut(),
            buffer: ptr::null_mut(),
        };
        assert!(
            (api.pjrt_client_create_error_buffer)(ptr::addr_of_mut!(err_buf_null_msg).cast())
                .is_null()
        );
        let mut uninit_args = crate::pjrt_types::PJRT_Client_CreateUninitializedBuffer_Args {
            struct_size: size_of::<crate::pjrt_types::PJRT_Client_CreateUninitializedBuffer_Args>(),
            extension_start: ptr::null_mut(),
            client,
            dims: dims.as_ptr(),
            num_dims: 1,
            element_type: 11,
            pad: 0,
            layout: ptr::null(),
            device: dev0,
            memory: ptr::null_mut(),
            buffer: ptr::null_mut(),
        };
        assert!(
            (api.pjrt_client_create_uninitialized_buffer)(ptr::addr_of_mut!(uninit_args).cast())
                .is_null()
        );

        for b in [
            buf_lhs,
            buf_rhs,
            out_buf,
            err_buf_null_msg.buffer,
            uninit_args.buffer,
        ] {
            let mut buf_del = crate::pjrt_types::PJRT_Buffer_Destroy_Args {
                struct_size: size_of::<crate::pjrt_types::PJRT_Buffer_Destroy_Args>(),
                extension_start: ptr::null_mut(),
                buffer: b,
            };
            assert!((api.pjrt_buffer_destroy)(ptr::addr_of_mut!(buf_del).cast()).is_null());
        }

        // TopologyDescription Deserialize / MakeCanonicalShapeForMemorySpace / GetMemorySpaceKindIds + null-handle contracts
        let mut topo_ser = crate::pjrt_types::PJRT_TopologyDescription_Serialize_Args {
            struct_size: size_of::<crate::pjrt_types::PJRT_TopologyDescription_Serialize_Args>(),
            extension_start: ptr::null_mut(),
            topology: ptr::null(),
            serialized_bytes: ptr::null(),
            serialized_bytes_size: 0,
            serialized_topology: ptr::null_mut(),
            serialized_topology_deleter: None,
        };
        assert!(
            (api.pjrt_topology_description_serialize)(ptr::addr_of_mut!(topo_ser).cast()).is_null()
        );
        let mut topo_deser = crate::pjrt_types::PJRT_TopologyDescription_Deserialize_Args {
            struct_size: size_of::<crate::pjrt_types::PJRT_TopologyDescription_Deserialize_Args>(),
            extension_start: ptr::null_mut(),
            serialized_topology: topo_ser.serialized_bytes,
            serialized_topology_size: topo_ser.serialized_bytes_size,
            topology: ptr::null_mut(),
        };
        assert!(
            (api.pjrt_topology_description_deserialize)(ptr::addr_of_mut!(topo_deser).cast())
                .is_null()
        );
        assert!(!topo_deser.topology.is_null());
        pjrt_serialized_artifact_deleter(topo_ser.serialized_topology.cast());
        topo_deser.serialized_topology = ptr::null();
        topo_deser.serialized_topology_size = 0;
        let mut topo_deser_empty = topo_deser;
        topo_deser_empty.topology = ptr::null_mut();
        assert!(
            (api.pjrt_topology_description_deserialize)(ptr::addr_of_mut!(topo_deser_empty).cast())
                .is_null()
        );

        let mut canon_layout = crate::pjrt_types::PJRT_Buffer_MemoryLayout {
            struct_size: size_of::<crate::pjrt_types::PJRT_Buffer_MemoryLayout>(),
            extension_start: ptr::null_mut(),
            minor_to_major: ptr::null(),
            minor_to_major_size: 0,
            tile_dims: ptr::null(),
            tile_dim_sizes: ptr::null(),
        };
        let mut mcs = crate::pjrt_types::PJRT_TopologyDescription_MakeCanonicalShapeForMemorySpace_Args {
            struct_size: size_of::<crate::pjrt_types::PJRT_TopologyDescription_MakeCanonicalShapeForMemorySpace_Args>(),
            extension_start: ptr::null_mut(),
            topology: topo_deser.topology,
            dims: dims.as_ptr(),
            num_dims: 1,
            element_type: 11,
            memory_space_kind: 0,
            layout: ptr::addr_of_mut!(canon_layout),
            reserved: 0,
            reserved1: 0,
            reserved2: 0,
            reserved3: 0,
        };
        assert!(
            (api.pjrt_topology_description_make_canonical_shape_for_memory_space)(
                ptr::addr_of_mut!(mcs).cast()
            )
            .is_null()
        );
        mcs.layout = ptr::null_mut();
        assert!(
            (api.pjrt_topology_description_make_canonical_shape_for_memory_space)(
                ptr::addr_of_mut!(mcs).cast()
            )
            .is_null()
        );

        let mut gmk = crate::pjrt_types::PJRT_TopologyDescription_GetMemorySpaceKindIds_Args {
            struct_size: size_of::<
                crate::pjrt_types::PJRT_TopologyDescription_GetMemorySpaceKindIds_Args,
            >(),
            extension_start: ptr::null_mut(),
            topology: topo_deser.topology,
            kind_ids: ptr::null(),
            num_kind_ids: 0,
        };
        assert!(
            (api.pjrt_topology_description_get_memory_space_kind_ids)(
                ptr::addr_of_mut!(gmk).cast()
            )
            .is_null()
        );
        assert!(gmk.num_kind_ids > 0);

        for t_del_p in [
            topo_deser.topology,
            topo_deser_empty.topology,
            ptr::null_mut(),
        ] {
            let mut td = crate::pjrt_types::PJRT_TopologyDescription_Destroy_Args {
                struct_size: size_of::<crate::pjrt_types::PJRT_TopologyDescription_Destroy_Args>(),
                extension_start: ptr::null_mut(),
                topology: t_del_p,
            };
            assert!(
                (api.pjrt_topology_description_destroy)(ptr::addr_of_mut!(td).cast()).is_null()
            );
        }

        // CreateViewOfDeviceBuffer with real device & callback + null client
        let mut view_args = crate::pjrt_types::PJRT_Client_CreateViewOfDeviceBuffer_Args {
            struct_size: size_of::<crate::pjrt_types::PJRT_Client_CreateViewOfDeviceBuffer_Args>(),
            extension_start: ptr::null_mut(),
            client,
            device_buffer_ptr: host_out.as_ptr().cast(),
            dims: dims.as_ptr(),
            num_dims: 1,
            element_type: 11,
            pad: 0,
            layout: ptr::null(),
            device: dev0,
            on_delete_callback: Some(view_del_cb),
            on_delete_callback_arg: ptr::null_mut(),
            stream: 0,
            buffer: ptr::null_mut(),
            memory: ptr::null_mut(),
            is_mutable: false,
        };
        assert!(
            (api.pjrt_client_create_view_of_device_buffer)(ptr::addr_of_mut!(view_args).cast())
                .is_null()
        );
        assert!(!view_args.buffer.is_null());
        let mut v_del = crate::pjrt_types::PJRT_Buffer_Destroy_Args {
            struct_size: size_of::<crate::pjrt_types::PJRT_Buffer_Destroy_Args>(),
            extension_start: ptr::null_mut(),
            buffer: view_args.buffer,
        };
        assert!((api.pjrt_buffer_destroy)(ptr::addr_of_mut!(v_del).cast()).is_null());
        view_args.client = ptr::null_mut();
        assert!(
            (api.pjrt_client_create_view_of_device_buffer)(ptr::addr_of_mut!(view_args).cast())
                .is_null()
        );

        // Layer 1 typed null-handle contract checks on remaining PJRT vtable entrypoints
        let mut null_lkp = crate::pjrt_types::PJRT_Client_LookupDevice_Args {
            struct_size: size_of::<crate::pjrt_types::PJRT_Client_LookupDevice_Args>(),
            extension_start: ptr::null_mut(),
            client: ptr::null_mut(),
            id: 0,
            pad: 0,
            device: ptr::null_mut(),
        };
        assert!(
            (api.pjrt_client_lookup_addressable_device)(ptr::addr_of_mut!(null_lkp).cast())
                .is_null()
        );
        let mut null_default_assign = crate::pjrt_types::PJRT_Client_DefaultDeviceAssignment_Args {
            struct_size: size_of::<crate::pjrt_types::PJRT_Client_DefaultDeviceAssignment_Args>(),
            extension_start: ptr::null_mut(),
            client: ptr::null_mut(),
            num_replicas: 1,
            num_partitions: 1,
            default_assignment_size: 1,
            default_assignment: ptr::null_mut(),
        };
        assert!(
            (api.pjrt_client_default_device_assignment)(
                ptr::addr_of_mut!(null_default_assign).cast()
            )
            .is_null()
        );
        let mut null_ugp = crate::pjrt_types::PJRT_Client_UpdateGlobalProcessInfo_Args {
            struct_size: size_of::<crate::pjrt_types::PJRT_Client_UpdateGlobalProcessInfo_Args>(),
            extension_start: ptr::null_mut(),
            client: ptr::null_mut(),
            processes: ptr::null_mut(),
            num_processes: 0,
        };
        assert!(
            (api.pjrt_client_update_global_process_info)(ptr::addr_of_mut!(null_ugp).cast())
                .is_null()
        );
        let mut null_load = crate::pjrt_types::PJRT_Client_Load_Args {
            struct_size: size_of::<crate::pjrt_types::PJRT_Client_Load_Args>(),
            extension_start: ptr::null_mut(),
            client: ptr::null_mut(),
            executable: ptr::null_mut(),
            compile_options: ptr::null(),
            compile_options_size: 0,
            loaded_executable: ptr::null_mut(),
        };
        assert!((api.pjrt_client_load)(ptr::addr_of_mut!(null_load).cast()).is_null());
        let mut null_ectx = crate::pjrt_types::PJRT_ExecuteContext_Destroy_Args {
            struct_size: size_of::<crate::pjrt_types::PJRT_ExecuteContext_Destroy_Args>(),
            extension_start: ptr::null_mut(),
            context: ptr::null_mut(),
        };
        assert!((api.pjrt_execute_context_destroy)(ptr::addr_of_mut!(null_ectx).cast()).is_null());
        let mut null_b_d2h = crate::pjrt_types::PJRT_Buffer_ToHostBuffer_Args {
            struct_size: size_of::<crate::pjrt_types::PJRT_Buffer_ToHostBuffer_Args>(),
            extension_start: ptr::null_mut(),
            src: ptr::null_mut(),
            host_layout: ptr::null_mut(),
            dst: ptr::null_mut(),
            dst_size: 0,
            event: ptr::null_mut(),
        };
        assert!((api.pjrt_buffer_to_host_buffer)(ptr::addr_of_mut!(null_b_d2h).cast()).is_null());
        let mut null_b_dims = crate::pjrt_types::PJRT_Buffer_Dimensions_Args {
            struct_size: size_of::<crate::pjrt_types::PJRT_Buffer_Dimensions_Args>(),
            extension_start: ptr::null_mut(),
            buffer: ptr::null_mut(),
            dims: ptr::null(),
            num_dims: 0,
        };
        assert!((api.pjrt_buffer_dimensions)(ptr::addr_of_mut!(null_b_dims).cast()).is_null());
        let mut null_b_et = crate::pjrt_types::PJRT_Buffer_ElementType_Args {
            struct_size: size_of::<crate::pjrt_types::PJRT_Buffer_ElementType_Args>(),
            extension_start: ptr::null_mut(),
            buffer: ptr::null_mut(),
            element_type: 0,
            pad: 0,
        };
        assert!((api.pjrt_buffer_element_type)(ptr::addr_of_mut!(null_b_et).cast()).is_null());
        let mut null_b_sz = crate::pjrt_types::PJRT_Buffer_OnDeviceSizeInBytes_Args {
            struct_size: size_of::<crate::pjrt_types::PJRT_Buffer_OnDeviceSizeInBytes_Args>(),
            extension_start: ptr::null_mut(),
            buffer: ptr::null_mut(),
            on_device_size_in_bytes: 0,
        };
        assert!(
            (api.pjrt_buffer_on_device_size_in_bytes)(ptr::addr_of_mut!(null_b_sz).cast())
                .is_null()
        );
        let mut null_b_c2m = crate::pjrt_types::PJRT_Buffer_CopyToMemory_Args {
            struct_size: size_of::<crate::pjrt_types::PJRT_Buffer_CopyToMemory_Args>(),
            extension_start: ptr::null_mut(),
            buffer: ptr::null_mut(),
            dst_memory: ptr::null_mut(),
            dst_buffer: ptr::null_mut(),
        };
        assert!((api.pjrt_buffer_copy_to_memory)(ptr::addr_of_mut!(null_b_c2m).cast()).is_null());
        let mut null_b_cr2h = crate::pjrt_types::PJRT_Buffer_CopyRawToHost_Args {
            struct_size: size_of::<crate::pjrt_types::PJRT_Buffer_CopyRawToHost_Args>(),
            extension_start: ptr::null_mut(),
            buffer: ptr::null_mut(),
            dst: ptr::null_mut(),
            offset: 0,
            transfer_size: 0,
            event: ptr::null_mut(),
        };
        assert!(
            (api.pjrt_buffer_copy_raw_to_host)(ptr::addr_of_mut!(null_b_cr2h).cast()).is_null()
        );
        drop(Box::from_raw(null_b_cr2h.event));
        let mut null_b_cr2hf = crate::pjrt_types::PJRT_Buffer_CopyRawToHostFuture_Args {
            struct_size: size_of::<crate::pjrt_types::PJRT_Buffer_CopyRawToHostFuture_Args>(),
            extension_start: ptr::null_mut(),
            buffer: ptr::null_mut(),
            offset: 0,
            transfer_size: 0,
            event: ptr::null_mut(),
            callback_data: ptr::null_mut(),
            future_ready_callback: ptr::null(),
        };
        assert!(
            (api.pjrt_buffer_copy_raw_to_host_future)(ptr::addr_of_mut!(null_b_cr2hf).cast())
                .is_null()
        );
        drop(Box::from_raw(null_b_cr2hf.event));
        let mut null_b_don = crate::pjrt_types::PJRT_Buffer_DonateWithControlDependency_Args {
            struct_size: size_of::<crate::pjrt_types::PJRT_Buffer_DonateWithControlDependency_Args>(
            ),
            extension_start: ptr::null_mut(),
            buffer: ptr::null_mut(),
            callback_data: ptr::null_mut(),
            dependency_callback: ptr::null(),
            out_buffer: ptr::null_mut(),
        };
        assert!(
            (api.pjrt_buffer_donate_with_control_dependency)(ptr::addr_of_mut!(null_b_don).cast())
                .is_null()
        );
        let mut null_b_bc = crate::pjrt_types::PJRT_Buffer_Bitcast_Args {
            struct_size: size_of::<crate::pjrt_types::PJRT_Buffer_Bitcast_Args>(),
            extension_start: ptr::null_mut(),
            buffer: ptr::null_mut(),
            element_type: 11,
            pad: 0,
            dims: ptr::null(),
            num_dims: 0,
            device_layout: ptr::null(),
            out_buffer: ptr::null_mut(),
        };
        assert!((api.pjrt_buffer_bitcast)(ptr::addr_of_mut!(null_b_bc).cast()).is_null());
        let mut lex_del = crate::pjrt_types::PJRT_LoadedExecutable_Destroy_Args {
            struct_size: size_of::<crate::pjrt_types::PJRT_LoadedExecutable_Destroy_Args>(),
            extension_start: ptr::null_mut(),
            executable: loaded_exec,
        };
        assert!((api.pjrt_loaded_executable_destroy)(ptr::addr_of_mut!(lex_del).cast()).is_null());
        let mut cli_del = crate::pjrt_types::PJRT_Client_Destroy_Args {
            struct_size: size_of::<crate::pjrt_types::PJRT_Client_Destroy_Args>(),
            extension_start: ptr::null_mut(),
            client,
        };
        assert!((api.pjrt_client_destroy)(ptr::addr_of_mut!(cli_del).cast()).is_null());
    }
}
