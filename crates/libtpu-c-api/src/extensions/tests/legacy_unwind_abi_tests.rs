//! Legacy struct-size negotiation, unwind containment, and compact `OpenXLA` ABI tests.

#![allow(
    clippy::cognitive_complexity,
    clippy::too_many_lines,
    clippy::similar_names,
    clippy::items_after_statements,
    clippy::float_cmp
)]

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

/// Exercises the remaining error, legacy-size, generation-specific, and unwind branches across all extension modules.
#[test]
fn test_remaining_extension_error_and_legacy_branches() {
    // SAFETY: All FFI argument structs and stack pointers are valid for the duration of each call.
    unsafe {
        assert!(!PJRT_FFI_GetExtension().is_null());
        let mut dummy_sz = [16_usize, 0_usize];
        assert_and_free_pjrt_error(
            dispatch_erased_extension_args(
                dummy_sz.as_mut_ptr().cast(),
                8,
                ptr::null(),
                unwinding_ext_invoker,
            ),
            13,
        );
        assert_and_free_pjrt_error(
            dispatch_erased_fallible_extension_args(
                dummy_sz.as_mut_ptr().cast(),
                8,
                ptr::null(),
                unwinding_fallible_ext_invoker,
            ),
            13,
        );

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

        // `topology.rs` line 929: out-of-bounds chip coord `[99, 99, 99]` on real topology
        let mut tc_v4 = crate::pjrt_types::PJRT_TopologyDescription_Create_Args {
            struct_size: size_of::<crate::pjrt_types::PJRT_TopologyDescription_Create_Args>(),
            extension_start: ptr::null_mut(),
            topology_name: c"v4".as_ptr(),
            topology_name_size: 2,
            create_options: ptr::null(),
            num_options: 0,
            topology: ptr::null_mut(),
        };
        assert!(crate::PJRT_TopologyDescription_Create(ptr::addr_of_mut!(tc_v4).cast()).is_null());
        let mut tc_v5e = crate::pjrt_types::PJRT_TopologyDescription_Create_Args {
            struct_size: size_of::<crate::pjrt_types::PJRT_TopologyDescription_Create_Args>(),
            extension_start: ptr::null_mut(),
            topology_name: c"v5e".as_ptr(),
            topology_name_size: 3,
            create_options: ptr::null(),
            num_options: 0,
            topology: ptr::null_mut(),
        };
        assert!(crate::PJRT_TopologyDescription_Create(ptr::addr_of_mut!(tc_v5e).cast()).is_null());

        let oob_coords = [99_i32, 99, 99];
        let mut ldfc_oob = PJRT_TpuTopology_LogiDeviceIdFromChipCoordAndIdx_Args {
            struct_size: size_of::<PJRT_TpuTopology_LogiDeviceIdFromChipCoordAndIdx_Args>(),
            extension_start: ptr::null_mut(),
            topology: tc_v4.topology.cast_const(),
            coords: oob_coords.as_ptr(),
            core_idx: 0,
            device_id_out: 0,
        };
        assert!(
            PJRT_TpuTopology_LogiDeviceIdFromChipCoordAndIdx(ptr::addr_of_mut!(ldfc_oob).cast())
                .is_null()
        );

        // `memory.rs`: V4 / V5e / 32-byte `PJRT_MemoryDescriptions_Get`, 48-byte `Destroy`, overflow `Allocate`, non-null `Kind`, unregistered `RawBuffer`
        for topo_p in [tc_v4.topology, tc_v5e.topology] {
            let desc_ptr = (*topo_p)
                .desc_ptrs
                .first()
                .copied()
                .unwrap_or(ptr::null_mut());
            let mut mdesc = PJRT_DeviceDescription_MemoryDescriptions_Args {
                struct_size: size_of::<PJRT_DeviceDescription_MemoryDescriptions_Args>(),
                extension_start: ptr::null_mut(),
                device_description: desc_ptr.cast_const(),
                memory_descriptions: ptr::null(),
                num_memory_descriptions: 0,
                default_memory_index: 0,
            };
            assert!(PJRT_MemoryDescriptions_Get(ptr::addr_of_mut!(mdesc).cast()).is_null());
            assert!(mdesc.num_memory_descriptions >= 3);
            let first_md = *mdesc.memory_descriptions;
            let mut mkind = PJRT_MemoryDescription_Kind_Args {
                struct_size: size_of::<PJRT_MemoryDescription_Kind_Args>(),
                extension_start: ptr::null_mut(),
                memory_description: first_md,
                kind: ptr::null(),
                kind_size: 0,
                kind_id: -1,
                pad: 0,
            };
            assert!(PJRT_MemoryDescription_Kind(ptr::addr_of_mut!(mkind).cast()).is_null());
            assert!(PJRT_MemoryDescriptions_Destroy(ptr::addr_of_mut!(mkind).cast()).is_null());
        }
        assert_and_free_pjrt_error(PJRT_MemoryDescriptions_Get(ptr::null_mut()), 3);
        assert_and_free_pjrt_error(PJRT_MemoryDescriptions_Destroy(ptr::null_mut()), 3);
        let mut md32 = PJRT_DeviceDescription_MemoryDescriptions_Args {
            struct_size: 8,
            extension_start: ptr::null_mut(),
            device_description: ptr::null(),
            memory_descriptions: ptr::null(),
            num_memory_descriptions: 0,
            default_memory_index: 0,
        };
        assert_and_free_pjrt_error(
            PJRT_MemoryDescriptions_Get(ptr::addr_of_mut!(md32).cast()),
            3,
        );
        assert_and_free_pjrt_error(
            PJRT_MemoryDescriptions_Destroy(ptr::addr_of_mut!(md32).cast()),
            3,
        );
        md32.struct_size = 32;
        assert!(PJRT_MemoryDescriptions_Get(ptr::addr_of_mut!(md32).cast()).is_null());

        let mut hma_overflow = PJRT_HostMemoryAllocator_Allocate_Args {
            struct_size: size_of::<PJRT_HostMemoryAllocator_Allocate_Args>(),
            extension_start: ptr::null_mut(),
            client,
            size: usize::MAX,
            numa_node: 0,
            pad: 0,
            ptr: ptr::null_mut(),
            deleter: None,
            deleter_arg: ptr::null_mut(),
        };
        assert!(
            PJRT_HostMemoryAllocator_Allocate(ptr::addr_of_mut!(hma_overflow).cast()).is_null()
        );
        assert!(hma_overflow.ptr.is_null());

        let empty_tiled =
            memory::alloc_registered_memory_layout(libtpu_core::types::MemoryLayout::Tiled {
                minor_to_major: Vec::new(),
                tile_dims: Vec::new(),
                tile_dim_sizes: Vec::new(),
            });
        let mut lser_empty = PJRT_Layouts_MemoryLayout_Serialize_Args {
            struct_size: size_of::<PJRT_Layouts_MemoryLayout_Serialize_Args>(),
            extension_start: ptr::null_mut(),
            layout: empty_tiled,
            serialized_bytes: ptr::null(),
            serialized_bytes_size: 0,
            serialized_layout: ptr::null_mut(),
            serialized_layout_deleter: None,
        };
        assert!(
            PJRT_Layouts_MemoryLayout_Serialize(ptr::addr_of_mut!(lser_empty).cast()).is_null()
        );
        pjrt_serialized_artifact_deleter(lser_empty.serialized_layout);
        let mut ldel_e = PJRT_Layouts_MemoryLayout_Destroy_Args {
            struct_size: size_of::<PJRT_Layouts_MemoryLayout_Destroy_Args>(),
            extension_start: ptr::null_mut(),
            layout: empty_tiled,
        };
        assert!(PJRT_Layouts_MemoryLayout_Destroy(ptr::addr_of_mut!(ldel_e).cast()).is_null());

        let test_buf = upload_f32_buffer(client, &[1.0, 2.0, 3.0, 4.0]);
        let mut rb_c = PJRT_RawBuffer_CreateViewOfDeviceBuffer_Args {
            struct_size: size_of::<PJRT_RawBuffer_CreateViewOfDeviceBuffer_Args>(),
            extension_start: ptr::null_mut(),
            buffer: test_buf,
            raw_buffer_out: ptr::null_mut(),
        };
        assert!(PJRT_RawBuffer_CreateRawAliasOfBuffer(ptr::addr_of_mut!(rb_c).cast()).is_null());
        let stale_rb = rb_c.raw_buffer_out;
        let mut rb_del = PJRT_RawBuffer_Destroy_Args {
            struct_size: size_of::<PJRT_RawBuffer_Destroy_Args>(),
            extension_start: ptr::null_mut(),
            raw_buffer: stale_rb,
        };
        assert!(PJRT_RawBuffer_Destroy(ptr::addr_of_mut!(rb_del).cast()).is_null());
        let unreg_rb = ptr::dangling_mut::<crate::pjrt_types::PJRT_RawBuffer>();
        rb_del.raw_buffer = unreg_rb;
        assert_and_free_pjrt_error(PJRT_RawBuffer_Destroy(ptr::addr_of_mut!(rb_del).cast()), 3);
        let mut rb_hp = PJRT_RawBuffer_GetHostPointer_Args {
            struct_size: size_of::<PJRT_RawBuffer_GetHostPointer_Args>(),
            extension_start: ptr::null_mut(),
            raw_buffer: unreg_rb.cast_const(),
            host_pointer_out: ptr::null_mut(),
        };
        assert_and_free_pjrt_error(
            PJRT_RawBuffer_GetHostPointer(ptr::addr_of_mut!(rb_hp).cast()),
            3,
        );
        let mut rb_sz = PJRT_RawBuffer_GetOnDeviceSizeInBytes_Args {
            struct_size: size_of::<PJRT_RawBuffer_GetOnDeviceSizeInBytes_Args>(),
            extension_start: ptr::null_mut(),
            raw_buffer: unreg_rb.cast_const(),
            on_device_size_in_bytes: 0,
        };
        assert_and_free_pjrt_error(
            PJRT_RawBuffer_GetOnDeviceSizeInBytes(ptr::addr_of_mut!(rb_sz).cast()),
            3,
        );
        let mut rb_ms = PJRT_RawBuffer_GetMemorySpace_Args {
            struct_size: size_of::<PJRT_RawBuffer_GetMemorySpace_Args>(),
            extension_start: ptr::null_mut(),
            raw_buffer: unreg_rb.cast_const(),
            memory_space_out: ptr::null_mut(),
        };
        assert_and_free_pjrt_error(
            PJRT_RawBuffer_GetMemorySpace(ptr::addr_of_mut!(rb_ms).cast()),
            3,
        );
        let mut host_tmp = [0_u8; 4];
        let mut rb_cp = PJRT_RawBuffer_CopyRaw_Args {
            struct_size: size_of::<PJRT_RawBuffer_CopyRaw_Args>(),
            extension_start: ptr::null_mut(),
            buffer: unreg_rb,
            host_ptr: host_tmp.as_mut_ptr().cast(),
            offset: 0,
            transfer_size: 4,
            event: ptr::null_mut(),
        };
        assert_and_free_pjrt_error(
            PJRT_RawBuffer_CopyRawHostToDevice(ptr::addr_of_mut!(rb_cp).cast()),
            3,
        );
        assert_and_free_pjrt_error(
            PJRT_RawBuffer_CopyRawDeviceToHost(ptr::addr_of_mut!(rb_cp).cast()),
            3,
        );
        assert!(PJRT_RawBuffer_CreateRawAliasOfBuffer(ptr::addr_of_mut!(rb_c).cast()).is_null());
        rb_cp.buffer = rb_c.raw_buffer_out;
        rb_cp.offset = -4;
        assert_and_free_pjrt_error(
            PJRT_RawBuffer_CopyRawHostToDevice(ptr::addr_of_mut!(rb_cp).cast()),
            3,
        );
        rb_cp.offset = 0;
        rb_cp.transfer_size = -4;
        assert_and_free_pjrt_error(
            PJRT_RawBuffer_CopyRawDeviceToHost(ptr::addr_of_mut!(rb_cp).cast()),
            3,
        );
        rb_del.raw_buffer = rb_c.raw_buffer_out;
        assert!(PJRT_RawBuffer_Destroy(ptr::addr_of_mut!(rb_del).cast()).is_null());

        // `megascale.rs`
        let mut ctx_c = PJRT_Megascale_CreateClientContextFromPjRtClient_Args {
            struct_size: size_of::<PJRT_Megascale_CreateClientContextFromPjRtClient_Args>(),
            extension_start: ptr::null_mut(),
            client,
            context_out: ptr::null_mut(),
        };
        assert!(PJRT_Megascale_CreateClientContext(ptr::addr_of_mut!(ctx_c).cast()).is_null());
        let ctx = ctx_c.context_out;
        for out_init in [0_usize, 2] {
            let mut st = PJRT_Megascale_SetTransportType_Args {
                struct_size: size_of::<PJRT_Megascale_SetTransportType_Args>(),
                extension_start: ptr::null_mut(),
                requested_transport_type: ctx as usize,
                transport_type_out: out_init,
            };
            assert!(PJRT_Megascale_SetTransportType(ptr::addr_of_mut!(st).cast()).is_null());
        }
        let mut st_zero = PJRT_Megascale_SetTransportType_Args {
            struct_size: size_of::<PJRT_Megascale_SetTransportType_Args>(),
            extension_start: ptr::null_mut(),
            requested_transport_type: 0,
            transport_type_out: 0,
        };
        assert!(PJRT_Megascale_SetTransportType(ptr::addr_of_mut!(st_zero).cast()).is_null());
        let mut log_with_cb = PJRT_Megascale_RegisterErrorHandler_Args {
            struct_size: size_of::<PJRT_Megascale_RegisterErrorHandler_Args>(),
            extension_start: ptr::null_mut(),
            callback_fn: Some(dummy_megascale_err_cb),
            handler_id_out: 0,
        };
        assert!(
            PJRT_Megascale_RegisterErrorHandler(ptr::addr_of_mut!(log_with_cb).cast()).is_null()
        );
        let mut le = PJRT_Megascale_LogError_Args {
            struct_size: size_of::<PJRT_Megascale_LogError_Args>(),
            extension_start: ptr::null_mut(),
            handle: ptr::null_mut(),
        };
        assert!(PJRT_Megascale_LogError(ptr::addr_of_mut!(le).cast()).is_null());
        let mut ue = PJRT_Megascale_UnregisterErrorHandler_Args {
            struct_size: size_of::<PJRT_Megascale_UnregisterErrorHandler_Args>(),
            extension_start: ptr::null_mut(),
            handle: ptr::null_mut(),
        };
        assert!(PJRT_Megascale_UnregisterErrorHandler(ptr::addr_of_mut!(ue).cast()).is_null());
        let mut clear_cb = PJRT_Megascale_RegisterErrorHandler_Args {
            struct_size: size_of::<PJRT_Megascale_RegisterErrorHandler_Args>(),
            extension_start: ptr::null_mut(),
            callback_fn: None,
            handler_id_out: 0,
        };
        assert!(PJRT_Megascale_RegisterErrorHandler(ptr::addr_of_mut!(clear_cb).cast()).is_null());
        assert!(PJRT_Megascale_LogError(ptr::addr_of_mut!(le).cast()).is_null());
        let mut dcn_null = PJRT_Megascale_GetDcnTopology_Args {
            struct_size: size_of::<PJRT_Megascale_GetDcnTopology_Args>(),
            extension_start: ptr::null_mut(),
            context: ptr::null_mut(),
            serialized_size: 0,
        };
        assert!(PJRT_Megascale_GetDcnTopology(ptr::addr_of_mut!(dcn_null).cast()).is_null());
        let mut del_ctx = PJRT_Megascale_DeleteClientContext_Args {
            struct_size: size_of::<PJRT_Megascale_DeleteClientContext_Args>(),
            extension_start: ptr::null_mut(),
            context: ctx,
        };
        assert!(PJRT_Megascale_DeleteClientContext(ptr::addr_of_mut!(del_ctx).cast()).is_null());
        let bogus_cfg = ctx.cast::<crate::pjrt_types::PJRT_MultiSlice_Config>();
        let mut ms_nd = PJRT_MultiSlice_Config_NumDevicesPerSlice_Args {
            struct_size: size_of::<PJRT_MultiSlice_Config_NumDevicesPerSlice_Args>(),
            extension_start: ptr::null_mut(),
            config: ptr::null(),
            num_slices: 0,
            num_devices_per_slice_map: 0,
        };
        assert!(
            PJRT_MultiSlice_Config_NumDevicesPerSlice(ptr::addr_of_mut!(ms_nd).cast()).is_null()
        );
        ms_nd.config = bogus_cfg.cast_const();
        assert_and_free_pjrt_error(
            PJRT_MultiSlice_Config_NumDevicesPerSlice(ptr::addr_of_mut!(ms_nd).cast()),
            3,
        );

        // `collectives.rs`
        let send_arr = [test_buf];
        let mut xh_rem = PJRT_CrossHostTransfers_Args {
            struct_size: size_of::<PJRT_CrossHostTransfers_Args>(),
            extension_start: ptr::null_mut(),
            client,
            buffers: send_arr.as_ptr(),
            num_buffers: 1,
            transfer_key: 4242,
            out_event: ptr::null_mut(),
        };
        assert!(
            PJRT_CrossHostTransfers_CopyToRemoteDevice(ptr::addr_of_mut!(xh_rem).cast()).is_null()
        );
        let mut xh_rem_del = PJRT_Event_Destroy_Args {
            struct_size: size_of::<PJRT_Event_Destroy_Args>(),
            extension_start: ptr::null_mut(),
            event: xh_rem.out_event,
        };
        assert!(PJRT_Event_Destroy(ptr::addr_of_mut!(xh_rem_del).cast()).is_null());
        let mut xh_recv = PJRT_CrossHostTransfers_Args {
            transfer_key: 4242,
            out_event: ptr::null_mut(),
            ..xh_rem
        };
        assert!(
            PJRT_CrossHostTransfers_ReceiveBuffers(ptr::addr_of_mut!(xh_recv).cast()).is_null()
        );
        xh_rem_del.event = xh_recv.out_event;
        assert!(PJRT_Event_Destroy(ptr::addr_of_mut!(xh_rem_del).cast()).is_null());
        xh_rem.client = ptr::null_mut();
        assert_and_free_pjrt_error(
            PJRT_CrossHostTransfers_SendBuffers(ptr::addr_of_mut!(xh_rem).cast()),
            3,
        );
        assert_and_free_pjrt_error(
            PJRT_CrossHostTransfers_ReceiveBuffers(ptr::addr_of_mut!(xh_rem).cast()),
            3,
        );
        let null_buf_arr: [*mut crate::pjrt_types::PJRT_Buffer; 1] = [ptr::null_mut()];
        xh_rem.client = client;
        xh_rem.buffers = null_buf_arr.as_ptr();
        assert_and_free_pjrt_error(
            PJRT_CrossHostTransfers_SendBuffers(ptr::addr_of_mut!(xh_rem).cast()),
            3,
        );

        let neg_devs = [-1_i32];
        let mut cc_bad = PJRT_Collectives_CreateCommunicator_Args {
            struct_size: size_of::<PJRT_Collectives_CreateCommunicator_Args>(),
            extension_start: ptr::null_mut(),
            collectives: ptr::null_mut(),
            device_ids: ptr::null(),
            num_devices: 1,
            communicator: ptr::null_mut(),
        };
        assert_and_free_pjrt_error(
            PJRT_Collectives_CreateCommunicator(ptr::addr_of_mut!(cc_bad).cast()),
            3,
        );
        cc_bad.device_ids = neg_devs.as_ptr();
        assert_and_free_pjrt_error(
            PJRT_Collectives_CreateCommunicator(ptr::addr_of_mut!(cc_bad).cast()),
            3,
        );

        let mut ts_bad = PJRT_Communicator_ToString_Args {
            struct_size: size_of::<PJRT_Communicator_ToString_Args>(),
            extension_start: ptr::null_mut(),
            communicator: ptr::null(),
            str_out: ptr::null(),
            str_size: 0,
        };
        assert_and_free_pjrt_error(
            PJRT_Communicator_ToString(ptr::addr_of_mut!(ts_bad).cast()),
            3,
        );

        let mut cc_ok = PJRT_Collectives_CreateCommunicator_Args {
            struct_size: size_of::<PJRT_Collectives_CreateCommunicator_Args>(),
            extension_start: ptr::null_mut(),
            collectives: ptr::null_mut(),
            device_ids: ptr::null(),
            num_devices: 0,
            communicator: ptr::null_mut(),
        };
        assert!(PJRT_Collectives_CreateCommunicator(ptr::addr_of_mut!(cc_ok).cast()).is_null());
        let comm = cc_ok.communicator;
        for bad_ranks in [&[-1_i32, 0][..], &[0_i32, -1][..], &[0_i32][..]] {
            let mut cp_neg = PJRT_Communicator_CollectivePermute_Args {
                struct_size: size_of::<PJRT_Communicator_CollectivePermute_Args>(),
                extension_start: ptr::null_mut(),
                communicator: comm,
                send_buffer: test_buf,
                recv_buffer: test_buf,
                target_ranks: bad_ranks.as_ptr(),
                count: bad_ranks.len(),
                event: ptr::null_mut(),
            };
            assert_and_free_pjrt_error(
                PJRT_Communicator_CollectivePermute(ptr::addr_of_mut!(cp_neg).cast()),
                3,
            );
        }
        let mut rs_bad = PJRT_Communicator_AllReduce_Args {
            struct_size: size_of::<PJRT_Communicator_AllReduce_Args>(),
            extension_start: ptr::null_mut(),
            communicator: ptr::null_mut(),
            send_buffer: test_buf,
            recv_buffer: test_buf,
            reduction_op: 0,
            pad: 0,
            count: 4,
            event: ptr::null_mut(),
        };
        assert_and_free_pjrt_error(
            PJRT_Communicator_AllReduce(ptr::addr_of_mut!(rs_bad).cast()),
            3,
        );
        assert_and_free_pjrt_error(
            PJRT_Communicator_ReduceScatter(ptr::addr_of_mut!(rs_bad).cast()),
            3,
        );
        rs_bad.communicator = comm;
        rs_bad.send_buffer = ptr::null_mut();
        assert_and_free_pjrt_error(
            PJRT_Communicator_ReduceScatter(ptr::addr_of_mut!(rs_bad).cast()),
            3,
        );
        let mut ag_bad = PJRT_Communicator_CollectivePermute_Args {
            struct_size: size_of::<PJRT_Communicator_CollectivePermute_Args>(),
            extension_start: ptr::null_mut(),
            communicator: ptr::null_mut(),
            send_buffer: test_buf,
            recv_buffer: test_buf,
            target_ranks: ptr::null(),
            count: 0,
            event: ptr::null_mut(),
        };
        assert_and_free_pjrt_error(
            PJRT_Communicator_AllGather(ptr::addr_of_mut!(ag_bad).cast()),
            3,
        );
        assert_and_free_pjrt_error(
            PJRT_Communicator_AllToAll(ptr::addr_of_mut!(ag_bad).cast()),
            3,
        );
        assert_and_free_pjrt_error(
            PJRT_Communicator_CollectivePermute(ptr::addr_of_mut!(ag_bad).cast()),
            3,
        );
        ag_bad.communicator = comm;
        ag_bad.send_buffer = ptr::null_mut();
        assert_and_free_pjrt_error(
            PJRT_Communicator_AllGather(ptr::addr_of_mut!(ag_bad).cast()),
            3,
        );
        assert_and_free_pjrt_error(
            PJRT_Communicator_AllToAll(ptr::addr_of_mut!(ag_bad).cast()),
            3,
        );
        assert_and_free_pjrt_error(
            PJRT_Communicator_CollectivePermute(ptr::addr_of_mut!(ag_bad).cast()),
            3,
        );

        let mut comm_del = PJRT_Communicator_Destroy_Args {
            struct_size: size_of::<PJRT_Communicator_Destroy_Args>(),
            extension_start: ptr::null_mut(),
            communicator: comm,
        };
        assert!(PJRT_Communicator_Destroy(ptr::addr_of_mut!(comm_del).cast()).is_null());

        // `profiler.rs`
        let p_api = &*profiler::NEGOTIATED_EXT_PROFILER.profiler_api;
        assert!((p_api.create)(ptr::null_mut()).is_null());
        assert!((p_api.start)(ptr::null_mut()).is_null());
        assert!((p_api.stop)(ptr::null_mut()).is_null());
        assert!((p_api.collect_data)(ptr::null_mut()).is_null());
        assert!((p_api.destroy)(ptr::null_mut()).is_null());
        assert_and_free_pjrt_error((p_api.error_message)(ptr::null_mut()), 3);
        assert_and_free_pjrt_error((p_api.error_get_code)(ptr::null_mut()), 3);
        assert_and_free_pjrt_error((p_api.error_destroy)(ptr::null_mut()), 3);

        let mut leg_create = [32_usize, 0, 0, 0];
        assert!((p_api.create)(leg_create.as_mut_ptr().cast()).is_null());
        let leg_inst = leg_create[3] as *mut crate::pjrt_types::PLUGIN_Profiler_Instance;
        assert!(!leg_inst.is_null());

        let mut leg_start = [16_usize, leg_inst as usize];
        assert!((p_api.start)(leg_start.as_mut_ptr().cast()).is_null());
        assert!((p_api.stop)(leg_start.as_mut_ptr().cast()).is_null());

        let mut p_cons_live = PLUGIN_Profiler_Consume_Args {
            struct_size: size_of::<PLUGIN_Profiler_Consume_Args>(),
            profiler: leg_inst,
            result: ptr::null_mut(),
        };
        assert!((p_api.consume)(ptr::addr_of_mut!(p_cons_live).cast()).is_null());
        let res_ptr = p_cons_live.result;
        let mut p_ser_bad = PLUGIN_Profiler_Serialize_Args {
            struct_size: size_of::<PLUGIN_Profiler_Serialize_Args>(),
            profiler: ptr::null_mut(),
            result: ptr::null(),
            buffer: ptr::null(),
            size_in_bytes: 0,
        };
        assert_and_free_pjrt_error((p_api.serialize)(ptr::addr_of_mut!(p_ser_bad).cast()), 3);
        let mut p_cdel = PLUGIN_Profiler_ConsumeResult_Destroy_Args {
            struct_size: size_of::<PLUGIN_Profiler_ConsumeResult_Destroy_Args>(),
            result: res_ptr,
        };
        assert!((p_api.consume_result_destroy)(ptr::addr_of_mut!(p_cdel).cast()).is_null());
        p_cdel.result = ptr::dangling_mut();
        assert_and_free_pjrt_error(
            (p_api.consume_result_destroy)(ptr::addr_of_mut!(p_cdel).cast()),
            3,
        );

        let mut leg_sz = 0_usize;
        let mut leg_cd = [
            24_usize,
            leg_inst as usize,
            0,
            ptr::addr_of_mut!(leg_sz) as usize,
        ];
        assert!((p_api.collect_data)(leg_cd.as_mut_ptr().cast()).is_null());
        let mut xbuf = vec![0_u8; leg_sz.max(1)];
        leg_cd[2] = xbuf.as_mut_ptr() as usize;
        assert!((p_api.collect_data)(leg_cd.as_mut_ptr().cast()).is_null());

        assert!((p_api.destroy)(leg_start.as_mut_ptr().cast()).is_null());
        p_cons_live.profiler = ptr::dangling_mut();
        assert_and_free_pjrt_error((p_api.consume)(ptr::addr_of_mut!(p_cons_live).cast()), 3);

        let prof_err = PJRT_Error_From_Code_Profiler_Helper();
        let mut pe_del = PLUGIN_Profiler_Error_Destroy_Args {
            struct_size: size_of::<PLUGIN_Profiler_Error_Destroy_Args>(),
            extension_start: ptr::null_mut(),
            error: prof_err,
        };
        assert!((p_api.error_destroy)(ptr::addr_of_mut!(pe_del).cast()).is_null());

        for t_del in [tc_v4.topology, tc_v5e.topology] {
            let mut td = crate::pjrt_types::PJRT_TopologyDescription_Destroy_Args {
                struct_size: size_of::<crate::pjrt_types::PJRT_TopologyDescription_Destroy_Args>(),
                extension_start: ptr::null_mut(),
                topology: t_del,
            };
            assert!(
                crate::PJRT_TopologyDescription_Destroy(ptr::addr_of_mut!(td).cast()).is_null()
            );
        }
        let mut bd = PJRT_Buffer_Destroy_Args {
            struct_size: size_of::<PJRT_Buffer_Destroy_Args>(),
            extension_start: ptr::null_mut(),
            buffer: test_buf,
        };
        assert!(PJRT_Buffer_Destroy(ptr::addr_of_mut!(bd).cast()).is_null());
        let mut cli_del = PJRT_Client_Destroy_Args {
            struct_size: size_of::<PJRT_Client_Destroy_Args>(),
            extension_start: ptr::null_mut(),
            client,
        };
        assert!(PJRT_Client_Destroy(ptr::addr_of_mut!(cli_del).cast()).is_null());
    }
}

/// Verifies `OpenXLA` `pjrt_c_api_abi_version_extension.h` compact (`16`/`24`/`32`/`48`-byte,
///
/// no-`extension_start`) argument layouts across all 12 `PJRT_AbiVersion_*` entrypoints.
#[test]
fn test_openxla_compact_abi_version_extension_layouts() {
    #[repr(C)]
    struct OxGetArgs {
        struct_size: usize,
        entity: *const std::ffi::c_void,
        abi_version: *mut crate::pjrt_types::PJRT_AbiVersion_Holder,
    }
    #[repr(C)]
    struct OxDestroyArgs {
        struct_size: usize,
        abi_version: *mut crate::pjrt_types::PJRT_AbiVersion_Holder,
    }
    #[repr(C)]
    struct OxCompatArgs {
        struct_size: usize,
        abi_version: *const crate::pjrt_types::PJRT_AbiVersion_Holder,
        other_abi_version: *const crate::pjrt_types::PJRT_AbiVersion_Holder,
    }
    #[repr(C)]
    struct OxPlatformIdArgs {
        struct_size: usize,
        abi_version: *const crate::pjrt_types::PJRT_AbiVersion_Holder,
        platform_id: u64,
    }
    #[repr(C)]
    struct OxToProtoArgs {
        struct_size: usize,
        abi_version: *const crate::pjrt_types::PJRT_AbiVersion_Holder,
        serialized_proto: *const std::os::raw::c_char,
        serialized_proto_size: usize,
        serialized_proto_holder: *mut std::ffi::c_void,
        serialized_proto_deleter: Option<extern "C" fn(*mut std::ffi::c_void)>,
    }
    #[repr(C)]
    struct OxFromProtoArgs {
        struct_size: usize,
        serialized_proto: *const std::os::raw::c_char,
        serialized_proto_size: usize,
        abi_version: *mut crate::pjrt_types::PJRT_AbiVersion_Holder,
    }

    // SAFETY: All FFI structs match `OpenXLA` `pjrt_c_api_abi_version_extension.h` exact sizes (`16`, `24`, `32`, `48`).
    unsafe {
        let mut rt_get = OxGetArgs {
            struct_size: size_of::<OxGetArgs>(),
            entity: ptr::null(),
            abi_version: ptr::null_mut(),
        };
        assert_eq!(rt_get.struct_size, 24);
        assert!(PJRT_AbiVersion_ClientRuntime(ptr::addr_of_mut!(rt_get).cast()).is_null());
        assert!(!rt_get.abi_version.is_null());

        let mut ex_get = OxGetArgs {
            struct_size: size_of::<OxGetArgs>(),
            entity: ptr::null(),
            abi_version: ptr::null_mut(),
        };
        assert!(PJRT_AbiVersion_ExecutableGet(ptr::addr_of_mut!(ex_get).cast()).is_null());
        assert!(!ex_get.abi_version.is_null());

        // PlatformId (`24` bytes)
        let mut rt_pid = OxPlatformIdArgs {
            struct_size: size_of::<OxPlatformIdArgs>(),
            abi_version: rt_get.abi_version,
            platform_id: 0,
        };
        assert!(PJRT_AbiVersion_RuntimePlatformId(ptr::addr_of_mut!(rt_pid).cast()).is_null());
        assert_ne!(rt_pid.platform_id, 0);
        let mut ex_pid = OxPlatformIdArgs {
            struct_size: size_of::<OxPlatformIdArgs>(),
            abi_version: ex_get.abi_version,
            platform_id: 0,
        };
        assert!(PJRT_AbiVersion_ExecutablePlatformId(ptr::addr_of_mut!(ex_pid).cast()).is_null());
        assert_eq!(ex_pid.platform_id, rt_pid.platform_id);

        // ToProto (`48` bytes with deleter at `+40`) + FromProto (`32` bytes)
        let mut rt_tp = OxToProtoArgs {
            struct_size: size_of::<OxToProtoArgs>(),
            abi_version: rt_get.abi_version,
            serialized_proto: ptr::null(),
            serialized_proto_size: 0,
            serialized_proto_holder: ptr::null_mut(),
            serialized_proto_deleter: None,
        };
        assert_eq!(rt_tp.struct_size, 48);
        assert!(PJRT_AbiVersion_RuntimeToProto(ptr::addr_of_mut!(rt_tp).cast()).is_null());
        assert!(rt_tp.serialized_proto_size > 0);
        assert!(rt_tp.serialized_proto_deleter.is_some());

        let mut ex_tp = OxToProtoArgs {
            struct_size: size_of::<OxToProtoArgs>(),
            abi_version: ex_get.abi_version,
            serialized_proto: ptr::null(),
            serialized_proto_size: 0,
            serialized_proto_holder: ptr::null_mut(),
            serialized_proto_deleter: None,
        };
        assert!(PJRT_AbiVersion_ExecutableToProto(ptr::addr_of_mut!(ex_tp).cast()).is_null());
        assert!(ex_tp.serialized_proto_size > 0);

        let mut rt_fp = OxFromProtoArgs {
            struct_size: size_of::<OxFromProtoArgs>(),
            serialized_proto: rt_tp.serialized_proto,
            serialized_proto_size: rt_tp.serialized_proto_size,
            abi_version: ptr::null_mut(),
        };
        assert_eq!(rt_fp.struct_size, 32);
        assert!(PJRT_AbiVersion_RuntimeFromProto(ptr::addr_of_mut!(rt_fp).cast()).is_null());
        let mut ex_fp = OxFromProtoArgs {
            struct_size: size_of::<OxFromProtoArgs>(),
            serialized_proto: ex_tp.serialized_proto,
            serialized_proto_size: ex_tp.serialized_proto_size,
            abi_version: ptr::null_mut(),
        };
        assert!(PJRT_AbiVersion_ExecutableFromProto(ptr::addr_of_mut!(ex_fp).cast()).is_null());

        if let Some(del) = rt_tp.serialized_proto_deleter {
            del(rt_tp.serialized_proto_holder);
        }
        if let Some(del) = ex_tp.serialized_proto_deleter {
            del(ex_tp.serialized_proto_holder);
        }

        // Compatible (`24` bytes -> NULL error) vs Incompatible (`24` bytes -> non-NULL error)
        let mut ok_rt_cmp = OxCompatArgs {
            struct_size: size_of::<OxCompatArgs>(),
            abi_version: rt_get.abi_version,
            other_abi_version: rt_fp.abi_version,
        };
        assert!(
            PJRT_AbiVersion_RuntimeCompatibleWithRuntime(ptr::addr_of_mut!(ok_rt_cmp).cast())
                .is_null()
        );
        let mut ok_ex_cmp = OxCompatArgs {
            struct_size: size_of::<OxCompatArgs>(),
            abi_version: rt_get.abi_version,
            other_abi_version: ex_fp.abi_version,
        };
        assert!(
            PJRT_AbiVersion_RuntimeCompatibleWithExecutable(ptr::addr_of_mut!(ok_ex_cmp).cast())
                .is_null()
        );

        use libtpu_core::proto::ProtoSchemaMessage as _;
        let foreign_rt_pb = libtpu_core::proto::RuntimeAbiVersionProto {
            platform: 0xDEAD_BEEF,
            version: Vec::from(&b"9.0.0-v2"[..]),
        }
        .encode_proto();
        let mut bad_rt_fp = OxFromProtoArgs {
            struct_size: size_of::<OxFromProtoArgs>(),
            serialized_proto: foreign_rt_pb.as_ptr().cast(),
            serialized_proto_size: foreign_rt_pb.len(),
            abi_version: ptr::null_mut(),
        };
        assert!(PJRT_AbiVersion_RuntimeFromProto(ptr::addr_of_mut!(bad_rt_fp).cast()).is_null());

        let foreign_ex_pb = libtpu_core::proto::ExecutableAbiVersionProto {
            platform: 0xDEAD_BEEF,
            version: Vec::from(&b"9.0.0-v2"[..]),
        }
        .encode_proto();
        let mut bad_ex_fp = OxFromProtoArgs {
            struct_size: size_of::<OxFromProtoArgs>(),
            serialized_proto: foreign_ex_pb.as_ptr().cast(),
            serialized_proto_size: foreign_ex_pb.len(),
            abi_version: ptr::null_mut(),
        };
        assert!(PJRT_AbiVersion_ExecutableFromProto(ptr::addr_of_mut!(bad_ex_fp).cast()).is_null());

        let mut fail_rt_cmp = OxCompatArgs {
            struct_size: size_of::<OxCompatArgs>(),
            abi_version: rt_get.abi_version,
            other_abi_version: bad_rt_fp.abi_version,
        };
        assert_and_free_pjrt_error(
            PJRT_AbiVersion_RuntimeCompatibleWithRuntime(ptr::addr_of_mut!(fail_rt_cmp).cast()),
            3,
        );
        let mut fail_ex_cmp = OxCompatArgs {
            struct_size: size_of::<OxCompatArgs>(),
            abi_version: rt_get.abi_version,
            other_abi_version: bad_ex_fp.abi_version,
        };
        assert_and_free_pjrt_error(
            PJRT_AbiVersion_RuntimeCompatibleWithExecutable(ptr::addr_of_mut!(fail_ex_cmp).cast()),
            3,
        );

        // Destroy (`16` bytes) across all allocated handles
        for h in [rt_get.abi_version, rt_fp.abi_version, bad_rt_fp.abi_version] {
            let mut d = OxDestroyArgs {
                struct_size: size_of::<OxDestroyArgs>(),
                abi_version: h,
            };
            assert_eq!(d.struct_size, 16);
            assert!(PJRT_AbiVersion_RuntimeDestroy(ptr::addr_of_mut!(d).cast()).is_null());
            assert!(d.abi_version.is_null());
        }
        for h in [ex_get.abi_version, ex_fp.abi_version, bad_ex_fp.abi_version] {
            let mut d = OxDestroyArgs {
                struct_size: size_of::<OxDestroyArgs>(),
                abi_version: h,
            };
            assert!(PJRT_AbiVersion_ExecutableDestroy(ptr::addr_of_mut!(d).cast()).is_null());
            assert!(d.abi_version.is_null());
        }
    }
}
