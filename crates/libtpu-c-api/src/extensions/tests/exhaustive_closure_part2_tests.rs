//! Exhaustive edge and error contracts for `MegaScale`, profiler, and remaining branches.

#![allow(
    clippy::cognitive_complexity,
    clippy::too_many_lines,
    clippy::similar_names,
    clippy::items_after_statements,
    clippy::float_cmp
)]

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

/// Shared FFI handle state passed into [`verify_megascale_profiler_and_closure`].
pub(super) struct ExhaustiveExtState<'a> {
    /// Active `PJRT_Client*` handle.
    pub(super) client: *mut PJRT_Client,
    /// Input `f32[4]` `PJRT_Buffer*`.
    pub(super) b_in: *mut PJRT_Buffer,
    /// Output `f32[4]` `PJRT_Buffer*`.
    pub(super) b_out: *mut PJRT_Buffer,
    /// Larger `f32[8]` `PJRT_Buffer*`.
    pub(super) b_big: *mut PJRT_Buffer,
    /// Reusable `PJRT_Client_Compile_Args`.
    pub(super) ccomp: &'a mut PJRT_Client_Compile_Args,
    /// Compiled `PJRT_LoadedExecutable*`.
    pub(super) exec_ptr: *mut crate::pjrt_types::PJRT_Executable,
    /// `TPU v5p` `PJRT_TopologyDescription_Create_Args`.
    pub(super) tc_v5p: &'a mut crate::pjrt_types::PJRT_TopologyDescription_Create_Args,
}

/// Completes sections 5–7 of the exhaustive extension contract test and destroys `client`.
///
/// # Arguments
///
/// * `state` - Live PJRT client, buffer, executable, and topology handles.
///
/// # Safety
///
/// All pointers in `state` must originate from `test_extensions_exhaustive_edge_and_error_contracts`.
pub(super) unsafe fn verify_megascale_profiler_and_closure(state: &mut ExhaustiveExtState<'_>) {
    let client = state.client;
    let b_in = state.b_in;
    let b_out = state.b_out;
    let b_big = state.b_big;
    let ccomp = &mut *state.ccomp;
    let exec_ptr = state.exec_ptr;
    let tc_v5p = &mut *state.tc_v5p;
    let corrupt_wire = [0xff_u8; 12];
    let dangling_rb = std::ptr::dangling_mut::<crate::pjrt_types::PJRT_RawBuffer>();
    let send_2 = [b_in, b_in];
    let mut tmp_byte = [0_u8; 4];
    let valid_ttir = b"module { tt.func @k() { tt.return } }";
    // SAFETY: Caller upholds valid FFI test handles.
    unsafe {
        // 5. Megascale: unregistered MultiSlice_Config error branches & cleared error callback AbortCollectives
        let dangling_ms = std::ptr::dangling_mut::<crate::pjrt_types::PJRT_MultiSlice_Config>();
        let mut ms_ns = PJRT_MultiSlice_Config_NumSlices_Args {
            struct_size: size_of::<PJRT_MultiSlice_Config_NumSlices_Args>(),
            extension_start: ptr::null_mut(),
            config: dangling_ms,
            num_slices: 0,
        };
        assert_and_free_pjrt_error(
            PJRT_MultiSlice_Config_NumSlices(ptr::addr_of_mut!(ms_ns).cast()),
            3,
        );
        let mut ms_nd = PJRT_MultiSlice_Config_NumDevicesPerSlice_Args {
            struct_size: size_of::<PJRT_MultiSlice_Config_NumDevicesPerSlice_Args>(),
            extension_start: ptr::null_mut(),
            config: dangling_ms,
            num_devices_per_slice_map: 0,
            num_slices: 0,
        };
        assert_and_free_pjrt_error(
            PJRT_MultiSlice_Config_NumDevicesPerSlice(ptr::addr_of_mut!(ms_nd).cast()),
            3,
        );
        let mut ms_sid = PJRT_MultiSlice_Config_SliceId_Args {
            struct_size: size_of::<PJRT_MultiSlice_Config_SliceId_Args>(),
            extension_start: ptr::null_mut(),
            config: dangling_ms,
            slice_id: 0,
        };
        assert_and_free_pjrt_error(
            PJRT_MultiSlice_Config_SliceId(ptr::addr_of_mut!(ms_sid).cast()),
            3,
        );
        let mut ms_ser = PJRT_MultiSlice_Config_Serialize_Args {
            struct_size: size_of::<PJRT_MultiSlice_Config_Serialize_Args>(),
            extension_start: ptr::null_mut(),
            config: dangling_ms,
            serialized_bytes: ptr::null(),
            serialized_bytes_size: 0,
            serialized_config: ptr::null_mut(),
        };
        assert_and_free_pjrt_error(
            PJRT_MultiSlice_Config_Serialize(ptr::addr_of_mut!(ms_ser).cast()),
            3,
        );
        let mut mg_ns = PJRT_Megascale_ConfigNumSlices_Args {
            struct_size: size_of::<PJRT_Megascale_ConfigNumSlices_Args>(),
            extension_start: ptr::null_mut(),
            config: dangling_ms,
            num_slices: 0,
        };
        assert_and_free_pjrt_error(
            PJRT_Megascale_ConfigNumSlices(ptr::addr_of_mut!(mg_ns).cast()),
            3,
        );
        let mut mg_nd = PJRT_Megascale_ConfigNumDevicesPerSlice_Args {
            struct_size: size_of::<PJRT_Megascale_ConfigNumDevicesPerSlice_Args>(),
            extension_start: ptr::null_mut(),
            config: dangling_ms,
            num_devices_per_slice: 0,
        };
        assert_and_free_pjrt_error(
            PJRT_Megascale_ConfigNumDevicesPerSlice(ptr::addr_of_mut!(mg_nd).cast()),
            3,
        );
        let mut mg_sid = PJRT_Megascale_ConfigSliceId_Args {
            struct_size: size_of::<PJRT_Megascale_ConfigSliceId_Args>(),
            extension_start: ptr::null_mut(),
            config: dangling_ms,
            slice_id: 0,
        };
        assert_and_free_pjrt_error(
            PJRT_Megascale_ConfigSliceId(ptr::addr_of_mut!(mg_sid).cast()),
            3,
        );
        let mut mg_inc = PJRT_Megascale_MultiSliceConfig_GetIncarnationId_Args {
            struct_size: size_of::<PJRT_Megascale_MultiSliceConfig_GetIncarnationId_Args>(),
            config: dangling_ms,
            incarnation_id: 0,
        };
        assert_and_free_pjrt_error(
            PJRT_Megascale_MultiSliceConfig_GetIncarnationId(ptr::addr_of_mut!(mg_inc).cast()),
            3,
        );
        let mut mg_gb = PJRT_Megascale_GlobalBarrier_Args {
            struct_size: size_of::<PJRT_Megascale_GlobalBarrier_Args>(),
            config: dangling_ms,
            barrier_id: ptr::null(),
            barrier_id_size: 0,
            timeout_ms: 0,
        };
        assert_and_free_pjrt_error(
            PJRT_Megascale_GlobalBarrier(ptr::addr_of_mut!(mg_gb).cast()),
            3,
        );

        for host_fn in [
            PJRT_Megascale_MultiSliceConfig_GetLocalHostId,
            PJRT_Megascale_MultiSliceConfig_GetNumHosts,
        ] {
            assert_and_free_pjrt_error(host_fn(ptr::null_mut()), 3);
            let mut small = [8_usize, 0, 0];
            assert_and_free_pjrt_error(host_fn(small.as_mut_ptr().cast()), 3);
            let mut bad_cfg = PJRT_Megascale_MultiSliceConfig_GetLocalHostId_Args {
                struct_size: 20,
                config: dangling_ms,
                local_host_id: 0,
                pad: 0,
            };
            assert_and_free_pjrt_error(host_fn(ptr::addr_of_mut!(bad_cfg).cast()), 3);
        }

        let mut reh_some = PJRT_Megascale_RegisterErrorHandler_Args {
            struct_size: size_of::<PJRT_Megascale_RegisterErrorHandler_Args>(),
            extension_start: ptr::null_mut(),
            callback_fn: Some(dummy_megascale_err_cb),
            handler_id_out: 0,
        };
        assert!(PJRT_Megascale_RegisterErrorHandler(ptr::addr_of_mut!(reh_some).cast()).is_null());
        let mut ac_some = PJRT_Megascale_AbortCollectives_Args {
            struct_size: size_of::<PJRT_Megascale_AbortCollectives_Args>(),
            extension_start: ptr::null_mut(),
            handle: ptr::null_mut(),
        };
        assert!(PJRT_Megascale_AbortCollectives(ptr::addr_of_mut!(ac_some).cast()).is_null());

        let mut reh_none = PJRT_Megascale_RegisterErrorHandler_Args {
            struct_size: size_of::<PJRT_Megascale_RegisterErrorHandler_Args>(),
            extension_start: ptr::null_mut(),
            callback_fn: None,
            handler_id_out: 0,
        };
        assert!(PJRT_Megascale_RegisterErrorHandler(ptr::addr_of_mut!(reh_none).cast()).is_null());
        let mut ac_none = PJRT_Megascale_AbortCollectives_Args {
            struct_size: size_of::<PJRT_Megascale_AbortCollectives_Args>(),
            extension_start: ptr::null_mut(),
            handle: ptr::null_mut(),
        };
        assert!(PJRT_Megascale_AbortCollectives(ptr::addr_of_mut!(ac_none).cast()).is_null());

        let mut ds_null = PJRT_Megascale_DiscoverSlices_Args {
            struct_size: size_of::<PJRT_Megascale_DiscoverSlices_Args>(),
            client_context: ptr::null_mut(),
            multi_slice_config: ptr::null_mut(),
        };
        assert!(PJRT_Megascale_DiscoverSlices(ptr::addr_of_mut!(ds_null).cast()).is_null());
        let mut msc_del0 = PJRT_MultiSlice_Config_Destroy_Args {
            struct_size: size_of::<PJRT_MultiSlice_Config_Destroy_Args>(),
            extension_start: ptr::null_mut(),
            config: ds_null.multi_slice_config,
        };
        assert!(PJRT_MultiSlice_Config_Destroy(ptr::addr_of_mut!(msc_del0).cast()).is_null());

        // 6. Profiler: null-handle Start/Stop/CollectData, valid Serialize, & negotiated profiler 40B/null branches
        let mut p_start_null = PLUGIN_Profiler_Start_Args {
            struct_size: size_of::<PLUGIN_Profiler_Start_Args>(),
            extension_start: ptr::null_mut(),
            profiler: ptr::null_mut(),
        };
        assert!(PLUGIN_Profiler_Start(ptr::addr_of_mut!(p_start_null).cast()).is_null());
        let mut p_stop_null = PLUGIN_Profiler_Stop_Args {
            struct_size: size_of::<PLUGIN_Profiler_Stop_Args>(),
            extension_start: ptr::null_mut(),
            profiler: ptr::null_mut(),
        };
        assert!(PLUGIN_Profiler_Stop(ptr::addr_of_mut!(p_stop_null).cast()).is_null());
        let mut p_cd_null = PLUGIN_Profiler_CollectData_Args {
            struct_size: size_of::<PLUGIN_Profiler_CollectData_Args>(),
            extension_start: ptr::null_mut(),
            profiler: ptr::null_mut(),
            buffer: ptr::null_mut(),
            size_in_bytes: ptr::null_mut(),
        };
        assert!(PLUGIN_Profiler_CollectData(ptr::addr_of_mut!(p_cd_null).cast()).is_null());

        let mut p_create = PLUGIN_Profiler_Create_Args {
            struct_size: size_of::<PLUGIN_Profiler_Create_Args>(),
            extension_start: ptr::null_mut(),
            options: ptr::null(),
            options_size: 0,
            profiler: ptr::null_mut(),
        };
        assert!(PLUGIN_Profiler_Create(ptr::addr_of_mut!(p_create).cast()).is_null());
        let p_inst = p_create.profiler;
        let mut p_direct_buf = [0_u8; 64];
        let mut p_direct_cap: usize = p_direct_buf.len();
        let mut p_cd_direct = PLUGIN_Profiler_CollectData_Args {
            struct_size: size_of::<PLUGIN_Profiler_CollectData_Args>(),
            extension_start: ptr::null_mut(),
            profiler: p_inst,
            buffer: p_direct_buf.as_mut_ptr(),
            size_in_bytes: ptr::addr_of_mut!(p_direct_cap),
        };
        assert!(PLUGIN_Profiler_CollectData(ptr::addr_of_mut!(p_cd_direct).cast()).is_null());
        let mut p_cons = PLUGIN_Profiler_Consume_Args {
            struct_size: size_of::<PLUGIN_Profiler_Consume_Args>(),
            profiler: p_inst,
            result: ptr::null_mut(),
        };
        assert!(PLUGIN_Profiler_Consume(ptr::addr_of_mut!(p_cons).cast()).is_null());
        let mut p_ser_ok = PLUGIN_Profiler_Serialize_Args {
            struct_size: size_of::<PLUGIN_Profiler_Serialize_Args>(),
            profiler: p_inst,
            result: p_cons.result,
            buffer: ptr::null(),
            size_in_bytes: 0,
        };
        assert!(PLUGIN_Profiler_Serialize(ptr::addr_of_mut!(p_ser_ok).cast()).is_null());
        assert!(p_ser_ok.size_in_bytes > 0);
        let mut p_cdel = PLUGIN_Profiler_ConsumeResult_Destroy_Args {
            struct_size: size_of::<PLUGIN_Profiler_ConsumeResult_Destroy_Args>(),
            result: p_cons.result,
        };
        assert!(PLUGIN_Profiler_ConsumeResult_Destroy(ptr::addr_of_mut!(p_cdel).cast()).is_null());
        p_cdel.result = ptr::null_mut();
        assert!(PLUGIN_Profiler_ConsumeResult_Destroy(ptr::addr_of_mut!(p_cdel).cast()).is_null());

        let neg_api = &*NEGOTIATED_EXT_PROFILER.profiler_api;
        for f in [
            neg_api.create,
            neg_api.destroy,
            neg_api.start,
            neg_api.stop,
            neg_api.collect_data,
        ] {
            assert!(f(ptr::null_mut()).is_null());
        }
        let mut neg_cr40 = PLUGIN_Profiler_Create_Args {
            struct_size: size_of::<PLUGIN_Profiler_Create_Args>(),
            extension_start: ptr::null_mut(),
            options: ptr::null(),
            options_size: 0,
            profiler: ptr::null_mut(),
        };
        assert!((neg_api.create)(ptr::addr_of_mut!(neg_cr40).cast()).is_null());
        let mut neg_st24 = PLUGIN_Profiler_Start_Args {
            struct_size: size_of::<PLUGIN_Profiler_Start_Args>(),
            extension_start: ptr::null_mut(),
            profiler: neg_cr40.profiler,
        };
        assert!((neg_api.start)(ptr::addr_of_mut!(neg_st24).cast()).is_null());
        assert!((neg_api.stop)(ptr::addr_of_mut!(neg_st24).cast()).is_null());
        let mut neg_sz = 0_usize;
        let mut neg_cd40 = PLUGIN_Profiler_CollectData_Args {
            struct_size: size_of::<PLUGIN_Profiler_CollectData_Args>(),
            extension_start: ptr::null_mut(),
            profiler: neg_cr40.profiler,
            buffer: ptr::null_mut(),
            size_in_bytes: ptr::addr_of_mut!(neg_sz),
        };
        assert!((neg_api.collect_data)(ptr::addr_of_mut!(neg_cd40).cast()).is_null());
        assert!((neg_api.destroy)(ptr::addr_of_mut!(neg_st24).cast()).is_null());

        let mut leg_null_inst = [16_usize, 0];
        assert!((neg_api.start)(leg_null_inst.as_mut_ptr().cast()).is_null());
        assert!((neg_api.stop)(leg_null_inst.as_mut_ptr().cast()).is_null());
        assert!((neg_api.destroy)(leg_null_inst.as_mut_ptr().cast()).is_null());
        let mut leg_null_cd = [32_usize, 0, 0, 0];
        assert!((neg_api.collect_data)(leg_null_cd.as_mut_ptr().cast()).is_null());

        let mut p_del = PLUGIN_Profiler_Destroy_Args {
            struct_size: size_of::<PLUGIN_Profiler_Destroy_Args>(),
            extension_start: ptr::null_mut(),
            profiler: p_inst,
        };
        assert!(PLUGIN_Profiler_Destroy(ptr::addr_of_mut!(p_del).cast()).is_null());

        // 7. Remaining branch & function closure across collectives, compiler, executable, megascale, memory & topology
        assert!(collectives::allocate_group_communicator(&[]).is_err());
        let neg_devs = [-1_i32];
        let mut dup_comm = PJRT_Collectives_CreateCommunicator_Args {
            struct_size: size_of::<PJRT_Collectives_CreateCommunicator_Args>(),
            extension_start: ptr::null_mut(),
            collectives: client.cast(),
            device_ids: neg_devs.as_ptr(),
            num_devices: 1,
            communicator: ptr::null_mut(),
        };
        assert_and_free_pjrt_error(
            PJRT_Collectives_CreateCommunicator(ptr::addr_of_mut!(dup_comm).cast()),
            3,
        );
        let same_devs = [0_i32, 0_i32];
        dup_comm.device_ids = same_devs.as_ptr();
        dup_comm.num_devices = 2;
        assert_and_free_pjrt_error(
            PJRT_Collectives_CreateCommunicator(ptr::addr_of_mut!(dup_comm).cast()),
            3,
        );

        // Non-null buffers with num_buffers == 0 + pending event destroyed before SendBuffers
        let mut xh_zero_cnt = PJRT_CrossHostTransfers_Args {
            struct_size: size_of::<PJRT_CrossHostTransfers_Args>(),
            extension_start: ptr::null_mut(),
            client,
            buffers: send_2.as_ptr(),
            num_buffers: 0,
            transfer_key: 777_889,
            out_event: ptr::null_mut(),
        };
        assert_and_free_pjrt_error(
            PJRT_CrossHostTransfers_SendBuffers(ptr::addr_of_mut!(xh_zero_cnt).cast()),
            3,
        );
        assert_and_free_pjrt_error(
            PJRT_CrossHostTransfers_MakeReceiveBuffers(ptr::addr_of_mut!(xh_zero_cnt).cast()),
            3,
        );

        let mut mr_one: [*mut PJRT_Buffer; 1] = [b_out];
        let mut xh_mrecv2 = PJRT_CrossHostTransfers_Args {
            struct_size: size_of::<PJRT_CrossHostTransfers_Args>(),
            extension_start: ptr::null_mut(),
            client,
            buffers: mr_one.as_mut_ptr().cast_const(),
            num_buffers: 1,
            transfer_key: 777_890,
            out_event: ptr::null_mut(),
        };
        assert!(
            PJRT_CrossHostTransfers_MakeReceiveBuffers(ptr::addr_of_mut!(xh_mrecv2).cast())
                .is_null()
        );
        let mut ed_early = PJRT_Event_Destroy_Args {
            struct_size: size_of::<PJRT_Event_Destroy_Args>(),
            extension_start: ptr::null_mut(),
            event: xh_mrecv2.out_event,
        };
        assert!(PJRT_Event_Destroy(ptr::addr_of_mut!(ed_early).cast()).is_null());
        let send_one = [b_in];
        let mut xh_send2 = PJRT_CrossHostTransfers_Args {
            struct_size: size_of::<PJRT_CrossHostTransfers_Args>(),
            extension_start: ptr::null_mut(),
            client,
            buffers: send_one.as_ptr(),
            num_buffers: 1,
            transfer_key: 777_890,
            out_event: ptr::null_mut(),
        };
        assert!(PJRT_CrossHostTransfers_SendBuffers(ptr::addr_of_mut!(xh_send2).cast()).is_null());
        ed_early.event = xh_send2.out_event;
        assert!(PJRT_Event_Destroy(ptr::addr_of_mut!(ed_early).cast()).is_null());

        // Deleted PJRT_Buffer propagation across collective, cross-host & RawBuffer operations
        let b_deleted = upload_f32_buffer(client, &[1.0; 4]);
        let mut create_rb_del = PJRT_RawBuffer_CreateViewOfDeviceBuffer_Args {
            struct_size: size_of::<PJRT_RawBuffer_CreateViewOfDeviceBuffer_Args>(),
            extension_start: ptr::null_mut(),
            buffer: b_deleted,
            raw_buffer_out: ptr::null_mut(),
        };
        assert!(
            PJRT_RawBuffer_CreateRawAliasOfBuffer(ptr::addr_of_mut!(create_rb_del).cast())
                .is_null()
        );
        let rb_del_backing = create_rb_del.raw_buffer_out;

        let mut del_buf_args = crate::pjrt_types::PJRT_Buffer_Delete_Args {
            struct_size: size_of::<crate::pjrt_types::PJRT_Buffer_Delete_Args>(),
            extension_start: ptr::null_mut(),
            buffer: b_deleted,
        };
        assert!(crate::PJRT_Buffer_Delete(ptr::addr_of_mut!(del_buf_args).cast()).is_null());

        let mut cp_dealloc = PJRT_RawBuffer_CopyRaw_Args {
            struct_size: size_of::<PJRT_RawBuffer_CopyRaw_Args>(),
            extension_start: ptr::null_mut(),
            buffer: rb_del_backing,
            host_ptr: tmp_byte.as_mut_ptr().cast(),
            offset: 0,
            transfer_size: 4,
            event: ptr::null_mut(),
        };
        assert_and_free_pjrt_error(
            PJRT_RawBuffer_CopyRawHostToDevice(ptr::addr_of_mut!(cp_dealloc).cast()),
            13,
        );
        assert_and_free_pjrt_error(
            PJRT_RawBuffer_CopyRawDeviceToHost(ptr::addr_of_mut!(cp_dealloc).cast()),
            13,
        );
        let mut rb_del_b = PJRT_RawBuffer_Destroy_Args {
            struct_size: size_of::<PJRT_RawBuffer_Destroy_Args>(),
            extension_start: ptr::null_mut(),
            raw_buffer: rb_del_backing,
        };
        assert!(PJRT_RawBuffer_Destroy(ptr::addr_of_mut!(rb_del_b).cast()).is_null());

        let mut c_tmp_args = PJRT_Collectives_CreateCommunicator_Args {
            struct_size: size_of::<PJRT_Collectives_CreateCommunicator_Args>(),
            extension_start: ptr::null_mut(),
            collectives: client.cast(),
            device_ids: ptr::null(),
            num_devices: 0,
            communicator: ptr::null_mut(),
        };
        assert!(
            PJRT_Collectives_CreateCommunicator(ptr::addr_of_mut!(c_tmp_args).cast()).is_null()
        );
        let comm_del = c_tmp_args.communicator;
        let mut ar_del = PJRT_Communicator_AllReduce_Args {
            struct_size: size_of::<PJRT_Communicator_AllReduce_Args>(),
            extension_start: ptr::null_mut(),
            communicator: comm_del,
            send_buffer: b_in,
            recv_buffer: ptr::null_mut(),
            reduction_op: 0,
            pad: 0,
            count: 4,
            event: ptr::null_mut(),
        };
        assert_and_free_pjrt_error(
            PJRT_Communicator_AllReduce(ptr::addr_of_mut!(ar_del).cast()),
            3,
        );
        ar_del.send_buffer = b_deleted;
        ar_del.recv_buffer = b_out;
        assert_and_free_pjrt_error(
            PJRT_Communicator_AllReduce(ptr::addr_of_mut!(ar_del).cast()),
            9,
        );
        assert_and_free_pjrt_error(
            PJRT_Communicator_ReduceScatter(ptr::addr_of_mut!(ar_del).cast()),
            9,
        );
        ar_del.send_buffer = b_in;
        ar_del.recv_buffer = b_deleted;
        assert_and_free_pjrt_error(
            PJRT_Communicator_AllReduce(ptr::addr_of_mut!(ar_del).cast()),
            9,
        );
        let mut ag_del = PJRT_Communicator_AllGather_Args {
            struct_size: size_of::<PJRT_Communicator_AllGather_Args>(),
            extension_start: ptr::null_mut(),
            communicator: comm_del,
            send_buffer: b_deleted,
            recv_buffer: b_out,
            count: 4,
            event: ptr::null_mut(),
        };
        assert_and_free_pjrt_error(
            PJRT_Communicator_AllGather(ptr::addr_of_mut!(ag_del).cast()),
            9,
        );
        ag_del.send_buffer = b_in;
        ag_del.recv_buffer = b_deleted;
        assert_and_free_pjrt_error(
            PJRT_Communicator_AllGather(ptr::addr_of_mut!(ag_del).cast()),
            13,
        );
        let mut cp_del = PJRT_Communicator_CollectivePermute_Args {
            struct_size: size_of::<PJRT_Communicator_CollectivePermute_Args>(),
            extension_start: ptr::null_mut(),
            communicator: comm_del,
            send_buffer: b_deleted,
            recv_buffer: b_out,
            target_ranks: ptr::null(),
            count: 0,
            event: ptr::null_mut(),
        };
        assert_and_free_pjrt_error(
            PJRT_Communicator_AllToAll(ptr::addr_of_mut!(cp_del).cast()),
            9,
        );
        assert_and_free_pjrt_error(
            PJRT_Communicator_CollectivePermute(ptr::addr_of_mut!(cp_del).cast()),
            9,
        );
        let del_arr = [b_deleted];
        let mut xh_del_buf = PJRT_CrossHostTransfers_Args {
            struct_size: size_of::<PJRT_CrossHostTransfers_Args>(),
            extension_start: ptr::null_mut(),
            client,
            buffers: del_arr.as_ptr(),
            num_buffers: 1,
            transfer_key: 777_891,
            out_event: ptr::null_mut(),
        };
        assert_and_free_pjrt_error(
            PJRT_CrossHostTransfers_SendBuffers(ptr::addr_of_mut!(xh_del_buf).cast()),
            9,
        );
        assert_and_free_pjrt_error(
            PJRT_CrossHostTransfers_ReceiveBuffers(ptr::addr_of_mut!(xh_del_buf).cast()),
            9,
        );
        let mut cd_tmp = PJRT_Communicator_Destroy_Args {
            struct_size: size_of::<PJRT_Communicator_Destroy_Args>(),
            extension_start: ptr::null_mut(),
            communicator: comm_del,
        };
        assert!(PJRT_Communicator_Destroy(ptr::addr_of_mut!(cd_tmp).cast()).is_null());
        let mut bd_del = PJRT_Buffer_Destroy_Args {
            struct_size: size_of::<PJRT_Buffer_Destroy_Args>(),
            extension_start: ptr::null_mut(),
            buffer: b_deleted,
        };
        assert!(PJRT_Buffer_Destroy(ptr::addr_of_mut!(bd_del).cast()).is_null());

        // Compiler remaining branches: Unregister null/empty, RunPhase invalid input, CompileToRelocatable format_size=0 / opts_size=0 / invalid MLIR, Relocatable_Name valid, Deserialize/Link size=0, Triton root variants, FreeAsm size=0, FFI Register_Handler handler=None
        let mut unreg_bad = PJRT_XlaTransform_Unregister_Args {
            struct_size: size_of::<PJRT_XlaTransform_Unregister_Args>(),
            extension_start: ptr::null_mut(),
            name: ptr::null(),
            name_size: 0,
        };
        assert_and_free_pjrt_error(
            PJRT_XlaTransform_Unregister(ptr::addr_of_mut!(unreg_bad).cast()),
            3,
        );

        let mut pc_get = PJRT_PhaseCompile_GetCompiler_Args {
            struct_size: size_of::<PJRT_PhaseCompile_GetCompiler_Args>(),
            extension_start: ptr::null_mut(),
            client,
            compiler_out: ptr::null_mut(),
        };
        assert!(PJRT_PhaseCompile_GetCompiler(ptr::addr_of_mut!(pc_get).cast()).is_null());
        let invalid_mlir = b"invalid {{{";
        let mut run_bad_in = PJRT_PhaseCompile_RunPhase_Args {
            struct_size: size_of::<PJRT_PhaseCompile_RunPhase_Args>(),
            extension_start: ptr::null_mut(),
            phase_compiler: pc_get.compiler_out,
            input_bytes: invalid_mlir.as_ptr().cast(),
            input_size: invalid_mlir.len(),
            phase_name: ptr::null(),
            output_status: 0,
        };
        assert!(PJRT_PhaseCompile_RunPhase(ptr::addr_of_mut!(run_bad_in).cast()).is_null());
        run_bad_in.phase_compiler = ptr::null_mut();
        assert!(PJRT_PhaseCompile_RunPhase(ptr::addr_of_mut!(run_bad_in).cast()).is_null());
        let mut pc_del = PJRT_PhaseCompile_Destroy_Args {
            struct_size: size_of::<PJRT_PhaseCompile_Destroy_Args>(),
            extension_start: ptr::null_mut(),
            handle: pc_get.compiler_out.cast(),
        };
        assert!(PJRT_PhaseCompile_DestroyCompiler(ptr::addr_of_mut!(pc_del).cast()).is_null());

        let mut valid_code = b"module @rel3 { func.func @main(%arg0: tensor<4xf32>, %arg1: tensor<4xf32>) -> tensor<4xf32> { %0 = stablehlo.add %arg0, %arg1 : tensor<4xf32> return %0 : tensor<4xf32> } }".to_vec();
        let prog_f0 = PJRT_Program {
            struct_size: size_of::<PJRT_Program>(),
            extension_start: ptr::null_mut(),
            code: valid_code.as_mut_ptr().cast(),
            code_size: valid_code.len(),
            format: c"mlir".as_ptr(),
            format_size: 0,
        };
        let dummy_o = [0x1a_u8, 0x00_u8];
        let mut ctr_f0 = PJRT_PhaseCompile_CompileToRelocatable_Args {
            struct_size: size_of::<PJRT_PhaseCompile_CompileToRelocatable_Args>(),
            extension_start: ptr::null_mut(),
            phase_compiler: ptr::null(),
            client: ptr::null_mut(),
            program: ptr::addr_of!(prog_f0),
            compile_options: dummy_o.as_ptr().cast(),
            compile_options_size: 0,
            topology: ptr::null(),
            relocatables: ptr::null(),
            num_relocatables: 0,
            relocatables_buffer: ptr::null_mut(),
        };
        assert!(PJRT_PhaseCompile_CompileToRelocatable(ptr::addr_of_mut!(ctr_f0).cast()).is_null());
        let rel3 = *ctr_f0.relocatables;
        let rel3_buf = ctr_f0.relocatables_buffer;

        let mut r_name_ok = PJRT_Relocatable_StringQuery_Args {
            struct_size: size_of::<PJRT_Relocatable_StringQuery_Args>(),
            extension_start: ptr::null_mut(),
            relocatable: rel3,
            value_ptr: ptr::null(),
            value_size: 0,
        };
        assert!(PJRT_Relocatable_Name(ptr::addr_of_mut!(r_name_ok).cast()).is_null());
        assert!(r_name_ok.value_size > 0);

        ctr_f0.compile_options = corrupt_wire.as_ptr().cast();
        ctr_f0.compile_options_size = corrupt_wire.len();
        assert_and_free_pjrt_error(
            PJRT_PhaseCompile_CompileToRelocatable(ptr::addr_of_mut!(ctr_f0).cast()),
            3,
        );

        let mut drel_sz0 = PJRT_PhaseCompile_DeserializeRelocatable_Args {
            struct_size: size_of::<PJRT_PhaseCompile_DeserializeRelocatable_Args>(),
            extension_start: ptr::null_mut(),
            phase_compiler: ptr::null(),
            serialized_relocatable: invalid_mlir.as_ptr().cast(),
            serialized_relocatable_size: 0,
            relocatable: ptr::null_mut(),
        };
        assert_and_free_pjrt_error(
            PJRT_PhaseCompile_DeserializeRelocatable(ptr::addr_of_mut!(drel_sz0).cast()),
            3,
        );

        let rel3_arr = [rel3];
        let mut lnk_sz0 = PJRT_PhaseCompile_LinkRelocatables_Args {
            struct_size: size_of::<PJRT_PhaseCompile_LinkRelocatables_Args>(),
            extension_start: ptr::null_mut(),
            phase_compiler: ptr::null(),
            relocatables: rel3_arr.as_ptr(),
            num_relocatables: 0,
            program: ptr::null(),
            compile_options: ptr::null(),
            compile_options_size: 0,
            topology: ptr::null(),
            executable: ptr::null_mut(),
        };
        assert_and_free_pjrt_error(
            PJRT_PhaseCompile_LinkRelocatables(ptr::addr_of_mut!(lnk_sz0).cast()),
            3,
        );

        let mut r3_del = PJRT_Relocatable_Destroy_Args {
            struct_size: size_of::<PJRT_Relocatable_Destroy_Args>(),
            extension_start: ptr::null_mut(),
            relocatable: rel3,
        };
        assert!(PJRT_Relocatable_Destroy(ptr::addr_of_mut!(r3_del).cast()).is_null());
        let mut b3_del = PJRT_PhaseCompile_Destroy_Args {
            struct_size: size_of::<PJRT_PhaseCompile_Destroy_Args>(),
            extension_start: ptr::null_mut(),
            handle: rel3_buf,
        };
        assert!(PJRT_PhaseCompile_CBuffersDestroy(ptr::addr_of_mut!(b3_del).cast()).is_null());

        let mut tc_sz0 = PJRT_Triton_Compile_Args {
            struct_size: size_of::<PJRT_Triton_Compile_Args>(),
            extension_start: ptr::null_mut(),
            module: valid_ttir.as_ptr().cast(),
            module_size: 0,
            arch_name: ptr::null(),
            arch_name_size: 0,
            num_warps: 4,
            num_ctas: 1,
            num_stages: 2,
            pad: 0,
            out_asm: ptr::null(),
            out_asm_size: 0,
            out_smem_bytes: 0,
        };
        assert_and_free_pjrt_error(PJRT_Triton_Compile(ptr::addr_of_mut!(tc_sz0).cast()), 3);

        for root_snip in [
            b"tt.func @k() { bad_op }".as_slice(),
            b"func.func @k() { bad_op }".as_slice(),
            b"stablehlo.custom { bad_op }".as_slice(),
            b"} module {".as_slice(),
        ] {
            tc_sz0.module = root_snip.as_ptr().cast();
            tc_sz0.module_size = root_snip.len();
            let err = PJRT_Triton_Compile(ptr::addr_of_mut!(tc_sz0).cast());
            if err.is_null() {
                PJRT_Triton_FreeAsm(tc_sz0.out_asm, tc_sz0.out_asm_size);
            } else {
                assert_and_free_pjrt_error(err, 13);
            }
        }
        PJRT_Triton_FreeAsm(c"x".as_ptr(), 0);

        let mut rh64_no_cb = PJRT_FFI_Register_Handler_Args {
            struct_size: 64,
            extension_start: ptr::null_mut(),
            target_name: ptr::null(),
            target_name_size: 0,
            handler: None,
            platform_name: ptr::null(),
            platform_name_size: 0,
            traits: 0,
            pad: 0,
        };
        assert!(PJRT_FFI_Register_Handler(ptr::addr_of_mut!(rh64_no_cb).cast()).is_null());
        rh64_no_cb.target_name = c"op2".as_ptr();
        rh64_no_cb.target_name_size = 3;
        assert!(PJRT_FFI_Register_Handler(ptr::addr_of_mut!(rh64_no_cb).cast()).is_null());

        // Executable SetTpuCompilationEnv non-null ptr with size == 0
        let mut set_env_sz0 = PJRT_TpuExecutable_SetTpuCompilationEnv_Args {
            struct_size: size_of::<PJRT_TpuExecutable_SetTpuCompilationEnv_Args>(),
            extension_start: ptr::null_mut(),
            executable: exec_ptr,
            serialized_env: corrupt_wire.as_ptr(),
            serialized_env_size: 0,
        };
        assert!(
            PJRT_TpuExecutable_SetTpuCompilationEnv(ptr::addr_of_mut!(set_env_sz0).cast())
                .is_null()
        );

        // Memory: Topology_GetDefaultLayout + RawBuffer_GetHostPointer unregistered
        let mut tdl = PJRT_Layouts_PJRT_Client_GetDefaultLayout_Args {
            struct_size: size_of::<PJRT_Layouts_PJRT_Client_GetDefaultLayout_Args>(),
            extension_start: ptr::null_mut(),
            client: tc_v5p.topology.cast(),
            elem_type: 11,
            pad: 0,
            dims: ptr::null(),
            num_dims: 0,
            layout: ptr::null_mut(),
        };
        assert!(PJRT_Layouts_Topology_GetDefaultLayout(ptr::addr_of_mut!(tdl).cast()).is_null());
        let mut tdl_del = PJRT_Layouts_MemoryLayout_Destroy_Args {
            struct_size: size_of::<PJRT_Layouts_MemoryLayout_Destroy_Args>(),
            extension_start: ptr::null_mut(),
            layout: tdl.layout,
        };
        assert!(PJRT_Layouts_MemoryLayout_Destroy(ptr::addr_of_mut!(tdl_del).cast()).is_null());

        let mut rb_hp_bad = PJRT_RawBuffer_GetHostPointer_Args {
            struct_size: size_of::<PJRT_RawBuffer_GetHostPointer_Args>(),
            extension_start: ptr::null_mut(),
            raw_buffer: dangling_rb,
            host_pointer_out: ptr::null_mut(),
        };
        assert_and_free_pjrt_error(
            PJRT_RawBuffer_GetHostPointer(ptr::addr_of_mut!(rb_hp_bad).cast()),
            3,
        );

        // Topology matching (0, 0, 0) coordinate
        let zero_coords = [0_i32, 0, 0];
        let mut matched_coord = PJRT_TpuTopology_LogiDeviceIdFromChipCoordAndIdx_Args {
            struct_size: size_of::<PJRT_TpuTopology_LogiDeviceIdFromChipCoordAndIdx_Args>(),
            extension_start: ptr::null_mut(),
            topology: tc_v5p.topology,
            coords: zero_coords.as_ptr(),
            core_idx: 0,
            device_id_out: 99,
        };
        assert!(
            PJRT_TpuTopology_LogiDeviceIdFromChipCoordAndIdx(
                ptr::addr_of_mut!(matched_coord).cast()
            )
            .is_null()
        );
        assert_eq!(matched_coord.device_id_out, 0);

        // Megascale: Destroy dangling config, LogError when callback is None, UnregisterErrorHandler down to 0, DiscoverSlices dangling & live
        let mut ms_del_bad = PJRT_MultiSlice_Config_Destroy_Args {
            struct_size: size_of::<PJRT_MultiSlice_Config_Destroy_Args>(),
            extension_start: ptr::null_mut(),
            config: dangling_ms,
        };
        assert_and_free_pjrt_error(
            PJRT_MultiSlice_Config_Destroy(ptr::addr_of_mut!(ms_del_bad).cast()),
            3,
        );

        let mut clear_cb_none = PJRT_Megascale_RegisterErrorHandler_Args {
            struct_size: size_of::<PJRT_Megascale_RegisterErrorHandler_Args>(),
            extension_start: ptr::null_mut(),
            callback_fn: None,
            handler_id_out: 0,
        };
        assert!(
            PJRT_Megascale_RegisterErrorHandler(ptr::addr_of_mut!(clear_cb_none).cast()).is_null()
        );
        let mut le_none = PJRT_Megascale_LogError_Args {
            struct_size: size_of::<PJRT_Megascale_LogError_Args>(),
            extension_start: ptr::null_mut(),
            handle: ptr::null_mut(),
        };
        assert!(PJRT_Megascale_LogError(ptr::addr_of_mut!(le_none).cast()).is_null());

        for _ in 0..16 {
            let mut ueh = PJRT_Megascale_UnregisterErrorHandler_Args {
                struct_size: size_of::<PJRT_Megascale_UnregisterErrorHandler_Args>(),
                extension_start: ptr::null_mut(),
                handle: ptr::null_mut(),
            };
            assert!(PJRT_Megascale_UnregisterErrorHandler(ptr::addr_of_mut!(ueh).cast()).is_null());
        }

        let dangling_ctx =
            std::ptr::dangling_mut::<crate::pjrt_types::PJRT_Megascale_ClientContext>();
        let mut ds_bad = PJRT_Megascale_DiscoverSlices_Args {
            struct_size: size_of::<PJRT_Megascale_DiscoverSlices_Args>(),
            client_context: dangling_ctx,
            multi_slice_config: ptr::null_mut(),
        };
        assert_and_free_pjrt_error(
            PJRT_Megascale_DiscoverSlices(ptr::addr_of_mut!(ds_bad).cast()),
            3,
        );

        let mut cctx_cr = PJRT_Megascale_CreateDefaultClientContext_Args {
            struct_size: size_of::<PJRT_Megascale_CreateDefaultClientContext_Args>(),
            extension_start: ptr::null_mut(),
            flags: 0,
            context_out: ptr::null_mut(),
        };
        assert!(PJRT_Megascale_CreateClientContext(ptr::addr_of_mut!(cctx_cr).cast()).is_null());
        ds_bad.client_context = cctx_cr.context_out;
        assert!(PJRT_Megascale_DiscoverSlices(ptr::addr_of_mut!(ds_bad).cast()).is_null());
        if !ds_bad.multi_slice_config.is_null() {
            let mut msc_del = PJRT_MultiSlice_Config_Destroy_Args {
                struct_size: size_of::<PJRT_MultiSlice_Config_Destroy_Args>(),
                extension_start: ptr::null_mut(),
                config: ds_bad.multi_slice_config,
            };
            assert!(PJRT_MultiSlice_Config_Destroy(ptr::addr_of_mut!(msc_del).cast()).is_null());
        }
        let mut cctx_del = PJRT_Megascale_DeleteClientContext_Args {
            struct_size: size_of::<PJRT_Megascale_DeleteClientContext_Args>(),
            extension_start: ptr::null_mut(),
            context: cctx_cr.context_out,
        };
        assert!(PJRT_Megascale_DeleteClientContext(ptr::addr_of_mut!(cctx_del).cast()).is_null());

        let mut ex_del2 = crate::pjrt_types::PJRT_Executable_Destroy_Args {
            struct_size: size_of::<crate::pjrt_types::PJRT_Executable_Destroy_Args>(),
            extension_start: ptr::null_mut(),
            executable: exec_ptr,
        };
        assert!(crate::PJRT_Executable_Destroy(ptr::addr_of_mut!(ex_del2).cast()).is_null());
        let mut lex_del = PJRT_LoadedExecutable_Destroy_Args {
            struct_size: size_of::<PJRT_LoadedExecutable_Destroy_Args>(),
            extension_start: ptr::null_mut(),
            executable: ccomp.executable,
        };
        assert!(PJRT_LoadedExecutable_Destroy(ptr::addr_of_mut!(lex_del).cast()).is_null());
        let mut td_v5p = crate::pjrt_types::PJRT_TopologyDescription_Destroy_Args {
            struct_size: size_of::<crate::pjrt_types::PJRT_TopologyDescription_Destroy_Args>(),
            extension_start: ptr::null_mut(),
            topology: tc_v5p.topology,
        };
        assert!(
            crate::PJRT_TopologyDescription_Destroy(ptr::addr_of_mut!(td_v5p).cast()).is_null()
        );
        for b_p in [b_in, b_out, b_big] {
            let mut bd = PJRT_Buffer_Destroy_Args {
                struct_size: size_of::<PJRT_Buffer_Destroy_Args>(),
                extension_start: ptr::null_mut(),
                buffer: b_p,
            };
            assert!(PJRT_Buffer_Destroy(ptr::addr_of_mut!(bd).cast()).is_null());
        }

        // Exercise GetDefaultLayout for Invalid (0) and Pred (1) 2D multi-tile serialization
        let dims_2d = [4_i64, 4];
        for elem_code in [0_i32, 1_i32] {
            let mut gdl = PJRT_Layouts_PJRT_Client_GetDefaultLayout_Args {
                struct_size: size_of::<PJRT_Layouts_PJRT_Client_GetDefaultLayout_Args>(),
                extension_start: ptr::null_mut(),
                client,
                elem_type: elem_code,
                pad: 0,
                dims: dims_2d.as_ptr(),
                num_dims: 2,
                layout: ptr::null_mut(),
            };
            assert!(PJRT_Layouts_Client_GetDefaultLayout(ptr::addr_of_mut!(gdl).cast()).is_null());
            assert!(!gdl.layout.is_null());
            let mut ser = PJRT_Layouts_MemoryLayout_Serialize_Args {
                struct_size: size_of::<PJRT_Layouts_MemoryLayout_Serialize_Args>(),
                extension_start: ptr::null_mut(),
                layout: gdl.layout,
                serialized_bytes: ptr::null(),
                serialized_bytes_size: 0,
                serialized_layout: ptr::null_mut(),
                serialized_layout_deleter: None,
            };
            assert!(PJRT_Layouts_MemoryLayout_Serialize(ptr::addr_of_mut!(ser).cast()).is_null());
            if let Some(del) = ser.serialized_layout_deleter {
                del(ser.serialized_layout);
            }
            let mut mld = PJRT_Layouts_MemoryLayout_Destroy_Args {
                struct_size: size_of::<PJRT_Layouts_MemoryLayout_Destroy_Args>(),
                extension_start: ptr::null_mut(),
                layout: gdl.layout,
            };
            assert!(PJRT_Layouts_MemoryLayout_Destroy(ptr::addr_of_mut!(mld).cast()).is_null());
        }

        let mut cli_del = PJRT_Client_Destroy_Args {
            struct_size: size_of::<PJRT_Client_Destroy_Args>(),
            extension_start: ptr::null_mut(),
            client,
        };
        assert!(PJRT_Client_Destroy(ptr::addr_of_mut!(cli_del).cast()).is_null());
    }
}
