//! Unit tests for null/edge contracts and `PJRT_TPU_LIBRARY_PATH` dynamic proxy loading.
#![allow(clippy::too_many_lines)]

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

#[test]
#[allow(clippy::too_many_lines)]
fn test_pjrt_core_null_and_edge_contracts() {
    // SAFETY: Testing PJRT C-API vtable entrypoints with valid `#[repr(C)]` argument structs.
    unsafe {
        let api = &*GetPjrtApi();

        let mut pattr = crate::pjrt_types::PJRT_Plugin_Attributes_Args {
            struct_size: size_of::<crate::pjrt_types::PJRT_Plugin_Attributes_Args>(),
            extension_start: ptr::null_mut(),
            attributes: ptr::null(),
            num_attributes: 0,
        };
        assert!((api.pjrt_plugin_attributes)(ptr::addr_of_mut!(pattr).cast()).is_null());
        assert!(pattr.num_attributes > 0);

        let mut dkind = crate::pjrt_types::PJRT_DeviceDescription_Kind_Args {
            struct_size: size_of::<crate::pjrt_types::PJRT_DeviceDescription_Kind_Args>(),
            extension_start: ptr::null_mut(),
            device_description: ptr::null(),
            device_kind: ptr::null(),
            device_kind_size: 0,
        };
        assert!((api.pjrt_device_description_kind)(ptr::addr_of_mut!(dkind).cast()).is_null());
        assert_eq!(dkind.device_kind_size, 11);

        let mut ev_err = crate::pjrt_types::PJRT_Event_Error_Args {
            struct_size: size_of::<crate::pjrt_types::PJRT_Event_Error_Args>(),
            extension_start: ptr::null_mut(),
            event: ptr::null_mut(),
        };
        assert!((api.pjrt_event_error)(ptr::addr_of_mut!(ev_err).cast()).is_null());

        let mut ev_aw = crate::pjrt_types::PJRT_Event_Await_Args {
            struct_size: size_of::<crate::pjrt_types::PJRT_Event_Await_Args>(),
            extension_start: ptr::null_mut(),
            event: ptr::null_mut(),
        };
        assert!((api.pjrt_event_await)(ptr::addr_of_mut!(ev_aw).cast()).is_null());

        let mut ev_rdy = crate::pjrt_types::PJRT_Event_OnReady_Args {
            struct_size: size_of::<crate::pjrt_types::PJRT_Event_OnReady_Args>(),
            extension_start: ptr::null_mut(),
            event: ptr::null_mut(),
            callback: None,
            user_arg: ptr::null_mut(),
        };
        assert!((api.pjrt_event_on_ready)(ptr::addr_of_mut!(ev_rdy).cast()).is_null());

        let mut ev_set = crate::pjrt_types::PJRT_Event_Set_Args {
            struct_size: size_of::<crate::pjrt_types::PJRT_Event_Set_Args>(),
            extension_start: ptr::null_mut(),
            event: ptr::null_mut(),
            error_code: 0,
            pad: 0,
            error_message: ptr::null(),
            error_message_size: 0,
        };
        assert!((api.pjrt_event_set)(ptr::addr_of_mut!(ev_set).cast()).is_null());

        let mut err_pay = crate::pjrt_types::PJRT_Error_ForEachPayload_Args {
            struct_size: size_of::<crate::pjrt_types::PJRT_Error_ForEachPayload_Args>(),
            extension_start: ptr::null_mut(),
            error: ptr::null(),
            visitor: None,
            user_arg: ptr::null_mut(),
        };
        assert!((api.pjrt_error_for_each_payload)(ptr::addr_of_mut!(err_pay).cast()).is_null());

        let mut pois = crate::pjrt_types::PJRT_Device_PoisonExecution_Args {
            struct_size: size_of::<crate::pjrt_types::PJRT_Device_PoisonExecution_Args>(),
            extension_start: ptr::null_mut(),
            device: ptr::null_mut(),
            launch_id: 0,
            error_code: 0,
            error_message: ptr::null(),
            error_message_size: 0,
            reserved0: 0,
            reserved1: 0,
            poisoned: false,
            pad: [0; 7],
        };
        assert!((api.pjrt_device_poison_execution)(ptr::addr_of_mut!(pois).cast()).is_null());
        assert!(pois.poisoned);

        let mut tracking_event_del = crate::pjrt_types::PJRT_AsyncTrackingEvent_Destroy_Args {
            struct_size: size_of::<crate::pjrt_types::PJRT_AsyncTrackingEvent_Destroy_Args>(),
            extension_start: ptr::null_mut(),
            event: ptr::null_mut(),
        };
        assert!(
            (api.pjrt_async_tracking_event_destroy)(ptr::addr_of_mut!(tracking_event_del).cast())
                .is_null()
        );

        let neg_dims = [-1_i64];
        let mut mcs_bad =
            crate::pjrt_types::PJRT_TopologyDescription_MakeCanonicalShapeForMemorySpace_Args {
                struct_size: size_of::<
                    crate::pjrt_types::PJRT_TopologyDescription_MakeCanonicalShapeForMemorySpace_Args,
                >(),
                extension_start: ptr::null_mut(),
                topology: ptr::null(),
                dims: neg_dims.as_ptr(),
                num_dims: 1,
                element_type: 11,
                memory_space_kind: 0,
                layout: ptr::null_mut(),
                reserved: 0,
                reserved1: 0,
                reserved2: 0,
                reserved3: 0,
            };
        assert!(
            (api.pjrt_topology_description_make_canonical_shape_for_memory_space)(
                ptr::addr_of_mut!(mcs_bad).cast()
            )
            .is_null()
        );

        let mut st_del = crate::pjrt_types::PJRT_CopyToDeviceStream_Destroy_Args {
            struct_size: size_of::<crate::pjrt_types::PJRT_CopyToDeviceStream_Destroy_Args>(),
            extension_start: ptr::null_mut(),
            stream: ptr::null_mut(),
        };
        assert!(
            (api.pjrt_copy_to_device_stream_destroy)(ptr::addr_of_mut!(st_del).cast()).is_null()
        );
        let mut st_add = crate::pjrt_types::PJRT_CopyToDeviceStream_AddChunk_Args {
            struct_size: size_of::<crate::pjrt_types::PJRT_CopyToDeviceStream_AddChunk_Args>(),
            extension_start: ptr::null_mut(),
            stream: ptr::null_mut(),
            chunk: ptr::null_mut(),
            transfer_complete: ptr::null_mut(),
        };
        assert!(
            (api.pjrt_copy_to_device_stream_add_chunk)(ptr::addr_of_mut!(st_add).cast()).is_null()
        );
        let mut ev_del = crate::pjrt_types::PJRT_Event_Destroy_Args {
            struct_size: size_of::<crate::pjrt_types::PJRT_Event_Destroy_Args>(),
            extension_start: ptr::null_mut(),
            event: st_add.transfer_complete,
        };
        assert!((api.pjrt_event_destroy)(ptr::addr_of_mut!(ev_del).cast()).is_null());

        let mut st_gran = crate::pjrt_types::PJRT_CopyToDeviceStream_GranuleSize_Args {
            struct_size: size_of::<crate::pjrt_types::PJRT_CopyToDeviceStream_GranuleSize_Args>(),
            extension_start: ptr::null_mut(),
            stream: ptr::null(),
            granule_size_in_bytes: 0,
        };
        assert!(
            (api.pjrt_copy_to_device_stream_granule_size)(ptr::addr_of_mut!(st_gran).cast())
                .is_null()
        );
        let mut st_cur = crate::pjrt_types::PJRT_CopyToDeviceStream_CurrentBytes_Args {
            struct_size: size_of::<crate::pjrt_types::PJRT_CopyToDeviceStream_CurrentBytes_Args>(),
            extension_start: ptr::null_mut(),
            stream: ptr::null(),
            current_bytes: -1,
        };
        assert!(
            (api.pjrt_copy_to_device_stream_current_bytes)(ptr::addr_of_mut!(st_cur).cast())
                .is_null()
        );

        let mut atm_del = crate::pjrt_types::PJRT_AsyncHostToDeviceTransferManager_Destroy_Args {
            struct_size: size_of::<
                crate::pjrt_types::PJRT_AsyncHostToDeviceTransferManager_Destroy_Args,
            >(),
            extension_start: ptr::null_mut(),
            transfer_manager: ptr::null_mut(),
        };
        assert!(
            crate::PJRT_AsyncHostToDeviceTransferManager_Destroy(ptr::addr_of_mut!(atm_del).cast())
                .is_null()
        );
        let mut atm_ret =
            crate::pjrt_types::PJRT_AsyncHostToDeviceTransferManager_RetrieveBuffer_Args {
                struct_size: size_of::<
                    crate::pjrt_types::PJRT_AsyncHostToDeviceTransferManager_RetrieveBuffer_Args,
                >(),
                extension_start: ptr::null_mut(),
                transfer_manager: ptr::null_mut(),
                buffer_index: 0,
                pad: 0,
                buffer_out: ptr::null_mut(),
            };
        assert!(
            crate::PJRT_AsyncHostToDeviceTransferManager_RetrieveBuffer(
                ptr::addr_of_mut!(atm_ret).cast()
            )
            .is_null()
        );
        let mut bdel = crate::pjrt_types::PJRT_Buffer_Destroy_Args {
            struct_size: size_of::<crate::pjrt_types::PJRT_Buffer_Destroy_Args>(),
            extension_start: ptr::null_mut(),
            buffer: atm_ret.buffer_out,
        };
        assert!((api.pjrt_buffer_destroy)(ptr::addr_of_mut!(bdel).cast()).is_null());

        let mut atm_sz = crate::pjrt_types::PJRT_AsyncHostToDeviceTransferManager_BufferSize_Args {
            struct_size: size_of::<
                crate::pjrt_types::PJRT_AsyncHostToDeviceTransferManager_BufferSize_Args,
            >(),
            extension_start: ptr::null_mut(),
            transfer_manager: ptr::null_mut(),
            buffer_index: 0,
            pad: 0,
            buffer_size: 0,
        };
        assert!(
            crate::PJRT_AsyncHostToDeviceTransferManager_BufferSize(
                ptr::addr_of_mut!(atm_sz).cast()
            )
            .is_null()
        );
        let mut atm_set_error =
            crate::pjrt_types::PJRT_AsyncHostToDeviceTransferManager_SetBufferError_Args {
                struct_size: size_of::<
                    crate::pjrt_types::PJRT_AsyncHostToDeviceTransferManager_SetBufferError_Args,
                >(),
                extension_start: ptr::null_mut(),
                transfer_manager: ptr::null_mut(),
                buffer_index: 0,
                error_code: 3,
                error_message: ptr::null(),
                pad0: 0,
                pad1: 0,
            };
        assert!(
            crate::PJRT_AsyncHostToDeviceTransferManager_SetBufferError(
                ptr::addr_of_mut!(atm_set_error).cast()
            )
            .is_null()
        );
        let mut atm_lit =
            crate::pjrt_types::PJRT_AsyncHostToDeviceTransferManager_TransferLiteral_Args {
                struct_size: size_of::<
                    crate::pjrt_types::PJRT_AsyncHostToDeviceTransferManager_TransferLiteral_Args,
                >(),
                extension_start: ptr::null_mut(),
                transfer_manager: ptr::null_mut(),
                buffer_index: 0,
                pad: 0,
                data: ptr::null(),
                shape_dims: ptr::null(),
                shape_num_dims: 0,
                shape_element_type: 11,
                pad1: 0,
                shape_layout: ptr::null(),
                done_with_h2d_transfer: ptr::null_mut(),
            };
        assert!(
            crate::PJRT_AsyncHostToDeviceTransferManager_TransferLiteral(
                ptr::addr_of_mut!(atm_lit).cast()
            )
            .is_null()
        );
        ev_del.event = atm_lit.done_with_h2d_transfer;
        assert!((api.pjrt_event_destroy)(ptr::addr_of_mut!(ev_del).cast()).is_null());

        let mut bfhb_null = crate::pjrt_types::PJRT_Client_BufferFromHostBuffer_Args {
            struct_size: size_of::<crate::pjrt_types::PJRT_Client_BufferFromHostBuffer_Args>(),
            extension_start: ptr::null_mut(),
            client: ptr::null_mut(),
            data: ptr::null(),
            element_type: 11,
            pad0: 0,
            dims: ptr::null(),
            num_dims: 0,
            byte_strides: ptr::null(),
            num_byte_strides: 0,
            host_buffer_semantics: 0,
            pad1: 0,
            device: ptr::null_mut(),
            memory: ptr::null_mut(),
            device_layout: ptr::null(),
            done_with_host_buffer: ptr::null_mut(),
            out_buffer: ptr::null_mut(),
        };
        assert!(
            (api.pjrt_client_buffer_from_host_buffer)(ptr::addr_of_mut!(bfhb_null).cast())
                .is_null()
        );
        bdel.buffer = bfhb_null.out_buffer;
        assert!((api.pjrt_buffer_destroy)(ptr::addr_of_mut!(bdel).cast()).is_null());
        ev_del.event = bfhb_null.done_with_host_buffer;
        assert!((api.pjrt_event_destroy)(ptr::addr_of_mut!(ev_del).cast()).is_null());

        let mut ah2d_null = crate::pjrt_types::PJRT_Client_CreateBuffersForAsyncHostToDevice_Args {
            struct_size: size_of::<
                crate::pjrt_types::PJRT_Client_CreateBuffersForAsyncHostToDevice_Args,
            >(),
            extension_start: ptr::null_mut(),
            client: ptr::null_mut(),
            shape_specs: ptr::null(),
            num_shape_specs: 0,
            device_layouts: ptr::null_mut(),
            num_device_layouts: 0,
            memory: ptr::null_mut(),
            transfer_manager: ptr::null_mut(),
        };
        assert!(
            (api.pjrt_client_create_buffers_for_async_host_to_device)(
                ptr::addr_of_mut!(ah2d_null).cast()
            )
            .is_null()
        );
        atm_del.transfer_manager = ah2d_null.transfer_manager;
        assert!(
            crate::PJRT_AsyncHostToDeviceTransferManager_Destroy(ptr::addr_of_mut!(atm_del).cast())
                .is_null()
        );

        let mut fab_null = crate::pjrt_types::PJRT_Client_FulfillAliasBuffer_Args {
            struct_size: size_of::<crate::pjrt_types::PJRT_Client_FulfillAliasBuffer_Args>(),
            extension_start: ptr::null_mut(),
            client: ptr::null_mut(),
            buffer: ptr::null_mut(),
            status_code: 0,
            pad: 0,
            error_message: ptr::null(),
            error_message_size: 0,
            fulfill_alias_buffer_cb: ptr::null_mut(),
        };
        assert!(
            (api.pjrt_client_fulfill_alias_buffer)(ptr::addr_of_mut!(fab_null).cast()).is_null()
        );

        let mut err_buf_msg = crate::pjrt_types::PJRT_Client_CreateErrorBuffer_Args {
            struct_size: size_of::<crate::pjrt_types::PJRT_Client_CreateErrorBuffer_Args>(),
            extension_start: ptr::null_mut(),
            client: ptr::null_mut(),
            error_code: 3,
            reserved: 0,
            error_message: c"bad".as_ptr(),
            error_message_size: 3,
            dims: ptr::null(),
            num_dims: 0,
            element_type: 11,
            reserved1: 0,
            layout: ptr::null(),
            device: ptr::null_mut(),
            memory: ptr::null_mut(),
            buffer: ptr::null_mut(),
        };
        assert!(
            (api.pjrt_client_create_error_buffer)(ptr::addr_of_mut!(err_buf_msg).cast()).is_null()
        );
        let mut bdel_only = crate::pjrt_types::PJRT_Buffer_Delete_Args {
            struct_size: size_of::<crate::pjrt_types::PJRT_Buffer_Delete_Args>(),
            extension_start: ptr::null_mut(),
            buffer: ptr::null_mut(),
        };
        assert!((api.pjrt_buffer_delete)(ptr::addr_of_mut!(bdel_only).cast()).is_null());
        let mut crth = crate::pjrt_types::PJRT_Buffer_CopyRawToHost_Args {
            struct_size: size_of::<crate::pjrt_types::PJRT_Buffer_CopyRawToHost_Args>(),
            extension_start: ptr::null_mut(),
            buffer: err_buf_msg.buffer,
            dst: ptr::null_mut(),
            offset: 0,
            transfer_size: 0,
            event: ptr::null_mut(),
        };
        assert!((api.pjrt_buffer_copy_raw_to_host)(ptr::addr_of_mut!(crth).cast()).is_null());
        ev_del.event = crth.event;
        assert!((api.pjrt_event_destroy)(ptr::addr_of_mut!(ev_del).cast()).is_null());
        bdel.buffer = err_buf_msg.buffer;
        assert!((api.pjrt_buffer_destroy)(ptr::addr_of_mut!(bdel).cast()).is_null());

        let mut ex_exec = crate::pjrt_types::PJRT_LoadedExecutable_Execute_Args {
            struct_size: size_of::<crate::pjrt_types::PJRT_LoadedExecutable_Execute_Args>(),
            extension_start: ptr::null_mut(),
            executable: ptr::null_mut(),
            options: ptr::null_mut(),
            argument_lists: ptr::null(),
            num_devices: 0,
            num_args: 0,
            output_lists: ptr::null(),
            device_complete_events: ptr::null_mut(),
            execute_device: ptr::null_mut(),
        };
        assert!((api.pjrt_loaded_executable_execute)(ptr::addr_of_mut!(ex_exec).cast()).is_null());
        let mut opt_prog_buf = crate::pjrt_types::PJRT_Program {
            struct_size: size_of::<crate::pjrt_types::PJRT_Program>(),
            extension_start: ptr::null_mut(),
            code: ptr::null_mut(),
            code_size: 0,
            format: ptr::null(),
            format_size: 0,
        };
        let mut ex_opt = crate::pjrt_types::PJRT_Executable_OptimizedProgram_Args {
            struct_size: size_of::<crate::pjrt_types::PJRT_Executable_OptimizedProgram_Args>(),
            extension_start: ptr::null_mut(),
            executable: ptr::null(),
            program: ptr::addr_of_mut!(opt_prog_buf),
        };
        assert!(
            (api.pjrt_executable_optimized_program)(ptr::addr_of_mut!(ex_opt).cast()).is_null()
        );
        let mut opt_code_vec = vec![0_u8; opt_prog_buf.code_size];
        opt_prog_buf.code = opt_code_vec.as_mut_ptr().cast();
        ex_opt.program = ptr::addr_of_mut!(opt_prog_buf);
        assert!(
            (api.pjrt_executable_optimized_program)(ptr::addr_of_mut!(ex_opt).cast()).is_null()
        );

        let mut ex_ser = crate::pjrt_types::PJRT_Executable_Serialize_Args {
            struct_size: size_of::<crate::pjrt_types::PJRT_Executable_Serialize_Args>(),
            extension_start: ptr::null_mut(),
            executable: ptr::null(),
            serialized_bytes: ptr::null(),
            serialized_bytes_size: 0,
            serialized_executable: ptr::null_mut(),
            serialized_executable_deleter: None,
        };
        assert!((api.pjrt_executable_serialize)(ptr::addr_of_mut!(ex_ser).cast()).is_null());
        pjrt_serialized_artifact_deleter(ex_ser.serialized_executable.cast());

        let mut ex_deser = crate::pjrt_types::PJRT_Executable_DeserializeAndLoad_Args {
            struct_size: size_of::<crate::pjrt_types::PJRT_Executable_DeserializeAndLoad_Args>(),
            extension_start: ptr::null_mut(),
            client: ptr::null_mut(),
            serialized_executable: ptr::null(),
            serialized_executable_size: 0,
            overridden_serialized_compile_options: ptr::null(),
            overridden_serialized_compile_options_size: 0,
            loaded_executable: ptr::null_mut(),
        };
        assert!(
            (api.pjrt_executable_deserialize_and_load)(ptr::addr_of_mut!(ex_deser).cast())
                .is_null()
        );
        ex_deser.struct_size = 48;
        assert!(
            (api.pjrt_executable_deserialize_and_load)(ptr::addr_of_mut!(ex_deser).cast())
                .is_null()
        );
        ex_deser.struct_size = 40;
        let short_deser_err =
            (api.pjrt_executable_deserialize_and_load)(ptr::addr_of_mut!(ex_deser).cast());
        assert!(!short_deser_err.is_null());
        drop(Box::from_raw(short_deser_err));

        let mut lex_delete = crate::pjrt_types::PJRT_LoadedExecutable_Delete_Args {
            struct_size: size_of::<crate::pjrt_types::PJRT_LoadedExecutable_Delete_Args>(),
            extension_start: ptr::null_mut(),
            executable: ptr::null_mut(),
        };
        assert!(
            (api.pjrt_loaded_executable_delete)(ptr::addr_of_mut!(lex_delete).cast()).is_null()
        );

        let mut ex_del_null = crate::pjrt_types::PJRT_Executable_Destroy_Args {
            struct_size: size_of::<crate::pjrt_types::PJRT_Executable_Destroy_Args>(),
            extension_start: ptr::null_mut(),
            executable: ptr::null_mut(),
        };
        assert!((api.pjrt_executable_destroy)(ptr::addr_of_mut!(ex_del_null).cast()).is_null());

        // Live client + buffer + transfer_manager edge branches
        let mut cc = crate::pjrt_types::PJRT_Client_Create_Args {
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
        assert!((api.pjrt_client_create)(ptr::addr_of_mut!(cc).cast()).is_null());
        let live_cli = cc.client;
        let live_dev0 = *(*live_cli)
            .addressable_device_ptrs
            .first()
            .unwrap_or(&ptr::null_mut());
        let vdims = [4_i64];
        let vhost = [1.0_f32; 4];
        let mut view_nocb = crate::pjrt_types::PJRT_Client_CreateViewOfDeviceBuffer_Args {
            struct_size: size_of::<crate::pjrt_types::PJRT_Client_CreateViewOfDeviceBuffer_Args>(),
            extension_start: ptr::null_mut(),
            client: live_cli,
            device_buffer_ptr: vhost.as_ptr().cast(),
            dims: vdims.as_ptr(),
            num_dims: 1,
            element_type: 11,
            pad: 0,
            layout: ptr::null(),
            device: live_dev0,
            on_delete_callback: None,
            on_delete_callback_arg: ptr::null_mut(),
            stream: 0,
            buffer: ptr::null_mut(),
            memory: ptr::null_mut(),
            is_mutable: false,
        };
        assert!(
            (api.pjrt_client_create_view_of_device_buffer)(ptr::addr_of_mut!(view_nocb).cast())
                .is_null()
        );
        let live_buf = view_nocb.buffer;

        let mut c2d_null = crate::pjrt_types::PJRT_Buffer_CopyToDevice_Args {
            struct_size: size_of::<crate::pjrt_types::PJRT_Buffer_CopyToDevice_Args>(),
            extension_start: ptr::null_mut(),
            buffer: live_buf,
            dst_device: ptr::null_mut(),
            dst_buffer: ptr::null_mut(),
        };
        assert!((api.pjrt_buffer_copy_to_device)(ptr::addr_of_mut!(c2d_null).cast()).is_null());
        assert!(c2d_null.dst_buffer.is_null());

        let mut copy_to_mem_null = crate::pjrt_types::PJRT_Buffer_CopyToMemory_Args {
            struct_size: size_of::<crate::pjrt_types::PJRT_Buffer_CopyToMemory_Args>(),
            extension_start: ptr::null_mut(),
            buffer: live_buf,
            dst_memory: ptr::null_mut(),
            dst_buffer: ptr::null_mut(),
        };
        assert!(
            (api.pjrt_buffer_copy_to_memory)(ptr::addr_of_mut!(copy_to_mem_null).cast()).is_null()
        );
        assert!(copy_to_mem_null.dst_buffer.is_null());

        let spec = crate::pjrt_types::PJRT_ShapeSpec {
            struct_size: size_of::<crate::pjrt_types::PJRT_ShapeSpec>(),
            extension_start: ptr::null_mut(),
            dims: vdims.as_ptr(),
            num_dims: 1,
            element_type: 11,
            pad: 0,
        };
        let mut ah2d_live = crate::pjrt_types::PJRT_Client_CreateBuffersForAsyncHostToDevice_Args {
            struct_size: size_of::<
                crate::pjrt_types::PJRT_Client_CreateBuffersForAsyncHostToDevice_Args,
            >(),
            extension_start: ptr::null_mut(),
            client: live_cli,
            shape_specs: ptr::addr_of!(spec),
            num_shape_specs: 1,
            device_layouts: ptr::null_mut(),
            num_device_layouts: 0,
            memory: ptr::null_mut(),
            transfer_manager: ptr::null_mut(),
        };
        assert!(
            (api.pjrt_client_create_buffers_for_async_host_to_device)(
                ptr::addr_of_mut!(ah2d_live).cast()
            )
            .is_null()
        );
        let live_tm = ah2d_live.transfer_manager;

        let mut td_null =
            crate::pjrt_types::PJRT_AsyncHostToDeviceTransferManager_TransferData_Args {
                struct_size: size_of::<
                    crate::pjrt_types::PJRT_AsyncHostToDeviceTransferManager_TransferData_Args,
                >(),
                extension_start: ptr::null_mut(),
                transfer_manager: live_tm,
                buffer_index: 0,
                pad: 0,
                data: ptr::null(),
                offset: 0,
                transfer_size: 0,
                is_last_transfer: true,
                pad1: [0; 7],
                done_with_h2d_transfer: ptr::null_mut(),
            };
        assert!(
            crate::PJRT_AsyncHostToDeviceTransferManager_TransferData(
                ptr::addr_of_mut!(td_null).cast()
            )
            .is_null()
        );
        ev_del.event = td_null.done_with_h2d_transfer;
        assert!((api.pjrt_event_destroy)(ptr::addr_of_mut!(ev_del).cast()).is_null());

        let mut am_null =
            crate::pjrt_types::PJRT_AsyncHostToDeviceTransferManager_AddMetadata_Args {
                struct_size: size_of::<
                    crate::pjrt_types::PJRT_AsyncHostToDeviceTransferManager_AddMetadata_Args,
                >(),
                extension_start: ptr::null_mut(),
                transfer_manager: live_tm,
                transfer_metadata: ptr::null(),
                num_metadata: 0,
            };
        assert!(
            crate::PJRT_AsyncHostToDeviceTransferManager_AddMetadata(
                ptr::addr_of_mut!(am_null).cast()
            )
            .is_null()
        );

        td_null.transfer_manager = ptr::null_mut();
        assert!(
            crate::PJRT_AsyncHostToDeviceTransferManager_TransferData(
                ptr::addr_of_mut!(td_null).cast()
            )
            .is_null()
        );
        ev_del.event = td_null.done_with_h2d_transfer;
        assert!((api.pjrt_event_destroy)(ptr::addr_of_mut!(ev_del).cast()).is_null());

        am_null.transfer_manager = ptr::null_mut();
        assert!(
            crate::PJRT_AsyncHostToDeviceTransferManager_AddMetadata(
                ptr::addr_of_mut!(am_null).cast()
            )
            .is_null()
        );

        let bad_utf8_name = [0xff_u8, 0xfe_u8];
        for (tname, tlen) in [
            (ptr::null::<std::os::raw::c_char>(), 0_usize),
            (c"x".as_ptr(), 0_usize),
            (bad_utf8_name.as_ptr().cast(), bad_utf8_name.len()),
            (c"unknown_gen".as_ptr(), 11_usize),
        ] {
            let mut tc = crate::pjrt_types::PJRT_TopologyDescription_Create_Args {
                struct_size: size_of::<crate::pjrt_types::PJRT_TopologyDescription_Create_Args>(),
                extension_start: ptr::null_mut(),
                topology_name: tname,
                topology_name_size: tlen,
                create_options: ptr::null(),
                num_options: 0,
                topology: ptr::null_mut(),
            };
            assert!((api.pjrt_topology_description_create)(ptr::addr_of_mut!(tc).cast()).is_null());
            let mut td = crate::pjrt_types::PJRT_TopologyDescription_Destroy_Args {
                struct_size: size_of::<crate::pjrt_types::PJRT_TopologyDescription_Destroy_Args>(),
                extension_start: ptr::null_mut(),
                topology: tc.topology,
            };
            assert!(
                (api.pjrt_topology_description_destroy)(ptr::addr_of_mut!(td).cast()).is_null()
            );
        }

        atm_del.transfer_manager = live_tm;
        assert!(
            crate::PJRT_AsyncHostToDeviceTransferManager_Destroy(ptr::addr_of_mut!(atm_del).cast())
                .is_null()
        );
        bdel.buffer = live_buf;
        assert!((api.pjrt_buffer_destroy)(ptr::addr_of_mut!(bdel).cast()).is_null());
        let mut cdel = crate::pjrt_types::PJRT_Client_Destroy_Args {
            struct_size: size_of::<crate::pjrt_types::PJRT_Client_Destroy_Args>(),
            extension_start: ptr::null_mut(),
            client: live_cli,
        };
        assert!((api.pjrt_client_destroy)(ptr::addr_of_mut!(cdel).cast()).is_null());
    }
}

/// Mock [`DynamicLibraryLoader`] exercising success, null-return, and load-failure branches.
struct MockExternalPjrtLoader {
    /// Mode selector (`0` = fail, `1` = return null, `2` = return `&GLOBAL_PJRT_API`).
    mode: u8,
}

impl DynamicLibraryLoader for MockExternalPjrtLoader {
    fn load_external_pjrt_api(
        &self,
        library_path: &libtpu_core::types::ExternalPjrtLibraryPath,
    ) -> libtpu_core::error::LibTpuResult<*const PJRT_Api> {
        match self.mode {
            0 => Err(
                libtpu_core::error::LibTpuError::external_pjrt_proxy_load_failed(
                    library_path.as_path().display().to_string(),
                    "GetPjrtApi",
                    String::from("mock dlopen error"),
                ),
            ),
            1 => Ok(ptr::null()),
            _ => Ok(ptr::addr_of!(GLOBAL_PJRT_API)),
        }
    }
}

#[test]
#[allow(clippy::too_many_lines)]
fn test_pjrt_tpu_library_path_external_proxy_and_loop_guard() {
    let ok_loader = MockExternalPjrtLoader { mode: 2 };
    let null_loader = MockExternalPjrtLoader { mode: 1 };
    let err_loader = MockExternalPjrtLoader { mode: 0 };

    // 1. Unset & empty string -> direct internal GLOBAL_PJRT_API without invoking loader
    assert_eq!(
        resolve_pjrt_api_with_proxy(None, None, None, &err_loader, false).ok(),
        Some(ptr::addr_of!(GLOBAL_PJRT_API))
    );
    assert_eq!(
        resolve_pjrt_api_with_proxy(None, Some("   "), None, &err_loader, false).ok(),
        Some(ptr::addr_of!(GLOBAL_PJRT_API))
    );

    // 2. Self-pointing path -> loop guard blocks self-dlopen recursion
    let tmp_self =
        std::env::temp_dir().join(format!("libtpu_proxy_self_guard_{}.so", std::process::id()));
    let _ = std::fs::write(&tmp_self, b"stub");
    let tmp_str = tmp_self.display().to_string();
    assert!(
        resolve_pjrt_api_with_proxy(None, Some(&tmp_str), Some(&tmp_self), &ok_loader, false,)
            .is_err()
    );
    let _ = std::fs::remove_file(&tmp_self);

    // 3. Loader failure & NULL GetPjrtApi return
    assert!(
        resolve_pjrt_api_with_proxy(
            None,
            Some("/nonexistent/mock_external_pjrt.so"),
            None,
            &err_loader,
            false,
        )
        .is_err()
    );
    assert!(
        resolve_pjrt_api_with_proxy(
            None,
            Some("/nonexistent/null_external_pjrt.so"),
            None,
            &null_loader,
            false,
        )
        .is_err()
    );

    // 4. Valid external proxy delegation + cache hit
    let unique_ext = format!("/tmp/valid_external_pjrt_{}.so", std::process::id());
    assert_eq!(
        resolve_pjrt_api_with_proxy(None, Some(&unique_ext), None, &ok_loader, true).ok(),
        Some(ptr::addr_of!(GLOBAL_PJRT_API))
    );
    // Second call with err_loader hits EXTERNAL_PJRT_PROXY_CACHE
    assert_eq!(
        resolve_pjrt_api_with_proxy(None, Some(&unique_ext), None, &err_loader, true).ok(),
        Some(ptr::addr_of!(GLOBAL_PJRT_API))
    );

    // 5. PosixDynamicLibraryLoader: missing file + valid system library missing GetPjrtApi
    let posix_loader = PosixDynamicLibraryLoader;
    let missing_ext = libtpu_core::types::ExternalPjrtLibraryPath::from_env_value(
        "/nonexistent/no_such_pjrt_0054.so",
    );
    assert!(missing_ext.is_some());
    if let Some(mp) = missing_ext {
        assert!(posix_loader.load_external_pjrt_api(&mp).is_err());
    }
    #[cfg(target_os = "macos")]
    let sys_libc = "/usr/lib/libSystem.B.dylib";
    #[cfg(target_os = "linux")]
    let sys_libc = "libc.so.6";
    #[cfg(unix)]
    if let Some(sp) = libtpu_core::types::ExternalPjrtLibraryPath::from_env_value(sys_libc) {
        assert!(posix_loader.load_external_pjrt_api(&sp).is_err());
    }
    let _ = current_self_library_path();
    #[cfg(unix)]
    {
        assert!(dladdr_path_for_symbol(ptr::null()).is_none());
        // SAFETY: Clearing any pending thread-local `dlerror()` string before querying null fallback.
        unsafe {
            let _ = libc::dlerror();
        }
        assert_eq!(current_dlerror_string(), "unknown dlopen/dlsym error");

        // Non-self `self_lib_path` + `use_cache = false` success branch
        assert_eq!(
            resolve_pjrt_api_with_proxy(
                None,
                Some(&unique_ext),
                Some(std::path::Path::new("/nonexistent/other_self_libtpu.so")),
                &ok_loader,
                false,
            )
            .ok(),
            Some(ptr::addr_of!(GLOBAL_PJRT_API))
        );

        // Build two minimal C shared libraries to exercise `dlsym("GetPjrtApi")` returning NULL vs valid pointer
        let pid = std::process::id();
        let null_c = std::env::temp_dir().join(format!("pjrt_null_stub_{pid}.c"));
        let null_so = std::env::temp_dir().join(format!("pjrt_null_stub_{pid}.so"));
        let ok_c = std::env::temp_dir().join(format!("pjrt_ok_stub_{pid}.c"));
        let ok_so = std::env::temp_dir().join(format!("pjrt_ok_stub_{pid}.so"));
        let _ = std::fs::write(&null_c, b"const void* GetPjrtApi(void) { return 0; }\n");
        let _ = std::fs::write(
            &ok_c,
            b"static long dummy_api[4] = {32, 0, 0, 0}; const void* GetPjrtApi(void) { return dummy_api; }\n",
        );
        let st_null = std::process::Command::new("cc")
            .args(["-shared", "-fPIC"])
            .arg(&null_c)
            .arg("-o")
            .arg(&null_so)
            .status();
        if st_null.is_ok_and(|s| s.success())
            && let Some(np) = libtpu_core::types::ExternalPjrtLibraryPath::from_env_value(
                &null_so.display().to_string(),
            )
        {
            assert!(posix_loader.load_external_pjrt_api(&np).is_err());
        }
        let st_ok = std::process::Command::new("cc")
            .args(["-shared", "-fPIC"])
            .arg(&ok_c)
            .arg("-o")
            .arg(&ok_so)
            .status();
        if st_ok.is_ok_and(|s| s.success())
            && let Some(op) = libtpu_core::types::ExternalPjrtLibraryPath::from_env_value(
                &ok_so.display().to_string(),
            )
        {
            assert!(posix_loader.load_external_pjrt_api(&op).is_ok());
        }
        let _ = std::fs::remove_file(&null_c);
        let _ = std::fs::remove_file(&null_so);
        let _ = std::fs::remove_file(&ok_c);
        let _ = std::fs::remove_file(&ok_so);
    }
}
