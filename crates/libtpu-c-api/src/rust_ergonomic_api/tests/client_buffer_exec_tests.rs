//! Unit tests for `libtpu_rs_*` client, buffer, P2P, compile, execute, and coordinator APIs.
#![allow(clippy::similar_names)]
#![allow(clippy::too_many_lines)]

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

#[test]
#[allow(clippy::too_many_lines)]
fn test_libtpu_rs_ergonomic_api_and_advanced_lifecycle() {
    // SAFETY: Testing all libtpu_rs_* entrypoints and advanced buffer/client/extension paths.
    unsafe {
        let bad_st = libtpu_rs_client_create(ptr::null_mut());
        assert_ne!(format!("{bad_st:?}"), "");
        assert_ne!(bad_st.code, 0);
        libtpu_rs_status_free(bad_st);
        libtpu_rs_status_free(c_status_ok());

        let mut rs_client: *mut PJRT_Client = ptr::null_mut();
        let st_ok = libtpu_rs_client_create(ptr::addr_of_mut!(rs_client));
        assert_eq!(st_ok.code, 0);
        assert_eq!(libtpu_rs_client_device_count(ptr::null()), -1);
        assert_eq!(libtpu_rs_client_device_count(rs_client), 4);

        let dims = [4_i64];
        let mut in0 = Vec::new();
        let mut in1 = Vec::new();
        for f in [2.0_f32, 4.0, 6.0, 8.0] {
            in0.extend_from_slice(&f.to_le_bytes());
        }
        for f in [1.0_f32, 2.0, 3.0, 4.0] {
            in1.extend_from_slice(&f.to_le_bytes());
        }

        let mut b0: *mut PJRT_Buffer = ptr::null_mut();
        let mut b1: *mut PJRT_Buffer = ptr::null_mut();
        let mut b_scalar: *mut PJRT_Buffer = ptr::null_mut();

        libtpu_rs_status_free(libtpu_rs_buffer_from_host(
            ptr::null_mut(),
            0,
            11,
            dims.as_ptr(),
            1,
            in0.as_ptr(),
            in0.len(),
            ptr::addr_of_mut!(b0),
        ));
        libtpu_rs_status_free(libtpu_rs_buffer_from_host(
            rs_client,
            0,
            999,
            dims.as_ptr(),
            1,
            in0.as_ptr(),
            in0.len(),
            ptr::addr_of_mut!(b0),
        ));
        let neg_dims = [-1_i64];
        libtpu_rs_status_free(libtpu_rs_buffer_from_host(
            rs_client,
            0,
            11,
            neg_dims.as_ptr(),
            1,
            in0.as_ptr(),
            in0.len(),
            ptr::addr_of_mut!(b0),
        ));
        libtpu_rs_status_free(libtpu_rs_buffer_from_host(
            rs_client,
            99,
            11,
            dims.as_ptr(),
            1,
            in0.as_ptr(),
            in0.len(),
            ptr::addr_of_mut!(b0),
        ));

        assert_eq!(
            libtpu_rs_buffer_from_host(
                rs_client,
                0,
                11,
                ptr::null(),
                0,
                ptr::null(),
                0,
                ptr::addr_of_mut!(b_scalar),
            )
            .code,
            0
        );
        assert_ne!(format!("{:?}", *b_scalar), "");
        libtpu_rs_buffer_destroy(b_scalar);

        assert_eq!(
            libtpu_rs_buffer_from_host(
                rs_client,
                0,
                11,
                dims.as_ptr(),
                1,
                in0.as_ptr(),
                in0.len(),
                ptr::addr_of_mut!(b0),
            )
            .code,
            0
        );
        assert_eq!(
            libtpu_rs_buffer_from_host(
                rs_client,
                0,
                11,
                dims.as_ptr(),
                1,
                in1.as_ptr(),
                in1.len(),
                ptr::addr_of_mut!(b1),
            )
            .code,
            0
        );

        let mut exec: *mut PJRT_LoadedExecutable = ptr::null_mut();
        let code_src = b"module @add { stablehlo.add }";
        libtpu_rs_status_free(libtpu_rs_compile(
            ptr::null_mut(),
            c"mlir".as_ptr(),
            code_src.as_ptr(),
            code_src.len(),
            ptr::addr_of_mut!(exec),
        ));
        libtpu_rs_status_free(libtpu_rs_compile(
            rs_client,
            c"bad".as_ptr(),
            code_src.as_ptr(),
            code_src.len(),
            ptr::addr_of_mut!(exec),
        ));
        assert_eq!(
            libtpu_rs_compile(
                rs_client,
                c"mlir".as_ptr(),
                code_src.as_ptr(),
                code_src.len(),
                ptr::addr_of_mut!(exec),
            )
            .code,
            0
        );

        let inputs = [b0.cast_const(), b1.cast_const()];
        let mut out_buf: *mut PJRT_Buffer = ptr::null_mut();
        libtpu_rs_status_free(libtpu_rs_execute(
            ptr::null(),
            0,
            inputs.as_ptr(),
            2,
            ptr::addr_of_mut!(out_buf),
        ));
        let null_inputs: [*const PJRT_Buffer; 1] = [ptr::null()];
        libtpu_rs_status_free(libtpu_rs_execute(
            exec,
            0,
            null_inputs.as_ptr(),
            1,
            ptr::addr_of_mut!(out_buf),
        ));
        libtpu_rs_status_free(libtpu_rs_execute(
            exec,
            99,
            ptr::null(),
            0,
            ptr::addr_of_mut!(out_buf),
        ));
        assert_eq!(
            libtpu_rs_execute(exec, 0, inputs.as_ptr(), 2, ptr::addr_of_mut!(out_buf)).code,
            0
        );

        let mut host_out = [0_u8; 16];
        libtpu_rs_status_free(libtpu_rs_buffer_to_host(
            ptr::null(),
            host_out.as_mut_ptr(),
            16,
        ));
        libtpu_rs_status_free(libtpu_rs_buffer_to_host(
            out_buf,
            host_out.as_mut_ptr(),
            1024,
        ));
        assert_eq!(
            libtpu_rs_buffer_to_host(out_buf, host_out.as_mut_ptr(), 16).code,
            0
        );
        let f0 = f32::from_le_bytes([host_out[0], host_out[1], host_out[2], host_out[3]]);
        assert!((f0 - 3.0).abs() < 1e-5);

        let mut rank_out: usize = 0;
        let mut queried_dims = [0_i64; 4];
        libtpu_rs_status_free(libtpu_rs_buffer_dimensions(
            ptr::null(),
            ptr::null_mut(),
            0,
            ptr::addr_of_mut!(rank_out),
        ));
        assert_eq!(
            libtpu_rs_buffer_dimensions(b0, ptr::null_mut(), 0, ptr::addr_of_mut!(rank_out)).code,
            0
        );
        assert_eq!(rank_out, 1);
        assert_eq!(
            libtpu_rs_buffer_dimensions(
                b0,
                queried_dims.as_mut_ptr(),
                4,
                ptr::addr_of_mut!(rank_out),
            )
            .code,
            0
        );
        assert_eq!(queried_dims[0], 4);
        assert_eq!(libtpu_rs_buffer_element_type(ptr::null()), 0);
        assert_eq!(libtpu_rs_buffer_element_type(b0), 11);

        let mut copied_buf: *mut PJRT_Buffer = ptr::null_mut();
        libtpu_rs_status_free(libtpu_rs_buffer_copy_to_device(
            ptr::null_mut(),
            b0,
            1,
            ptr::addr_of_mut!(copied_buf),
        ));
        libtpu_rs_status_free(libtpu_rs_buffer_copy_to_device(
            rs_client,
            b0,
            99,
            ptr::addr_of_mut!(copied_buf),
        ));
        assert_eq!(
            libtpu_rs_buffer_copy_to_device(rs_client, b0, 1, ptr::addr_of_mut!(copied_buf)).code,
            0
        );
        libtpu_rs_buffer_destroy(copied_buf);

        let mut multi_outs: [*mut PJRT_Buffer; 1] = [ptr::null_mut()];
        libtpu_rs_status_free(libtpu_rs_execute_multi(
            ptr::null(),
            0,
            inputs.as_ptr(),
            2,
            multi_outs.as_mut_ptr(),
            1,
        ));
        libtpu_rs_status_free(libtpu_rs_execute_multi(
            exec,
            0,
            null_inputs.as_ptr(),
            1,
            multi_outs.as_mut_ptr(),
            1,
        ));
        libtpu_rs_status_free(libtpu_rs_execute_multi(
            exec,
            99,
            ptr::null(),
            0,
            multi_outs.as_mut_ptr(),
            1,
        ));
        assert_eq!(
            libtpu_rs_execute_multi(exec, 0, inputs.as_ptr(), 2, multi_outs.as_mut_ptr(), 1).code,
            0
        );
        libtpu_rs_buffer_destroy(multi_outs[0]);

        let mut ser_len: usize = 0;
        libtpu_rs_status_free(libtpu_rs_executable_serialize(
            ptr::null(),
            ptr::null_mut(),
            0,
            ptr::addr_of_mut!(ser_len),
        ));
        assert_eq!(
            libtpu_rs_executable_serialize(exec, ptr::null_mut(), 0, ptr::addr_of_mut!(ser_len))
                .code,
            0
        );
        assert!(ser_len > 0);
        let mut ser_bytes = vec![0_u8; ser_len];
        assert_eq!(
            libtpu_rs_executable_serialize(
                exec,
                ser_bytes.as_mut_ptr(),
                ser_len,
                ptr::addr_of_mut!(ser_len),
            )
            .code,
            0
        );

        let mut deser_exec: *mut PJRT_LoadedExecutable = ptr::null_mut();
        libtpu_rs_status_free(libtpu_rs_executable_deserialize(
            ptr::null_mut(),
            ser_bytes.as_ptr(),
            ser_len,
            ptr::addr_of_mut!(deser_exec),
        ));
        libtpu_rs_status_free(libtpu_rs_executable_deserialize(
            rs_client,
            b"bad".as_ptr(),
            3,
            ptr::addr_of_mut!(deser_exec),
        ));
        assert_eq!(
            libtpu_rs_executable_deserialize(
                rs_client,
                ser_bytes.as_ptr(),
                ser_len,
                ptr::addr_of_mut!(deser_exec),
            )
            .code,
            0
        );
        libtpu_rs_executable_destroy(deser_exec);

        assert_eq!(
            libtpu_rs_executable_fingerprint(ptr::null(), ptr::null_mut(), 0),
            0
        );
        assert_eq!(
            libtpu_rs_executable_fingerprint(exec, ptr::null_mut(), 0),
            32
        );
        let mut fp_buf = [0 as c_char; 40];
        assert_eq!(
            libtpu_rs_executable_fingerprint(exec, fp_buf.as_mut_ptr(), 0),
            32
        );
        assert_eq!(
            libtpu_rs_executable_fingerprint(exec, fp_buf.as_mut_ptr(), fp_buf.len()),
            32
        );
        assert_eq!(libtpu_rs_executable_flops(ptr::null()), 0.0);
        assert!(libtpu_rs_executable_flops(exec) > 0.0);

        assert_eq!(
            libtpu_rs_disassemble_executable_llo(ptr::null(), ptr::null_mut(), 0),
            0
        );
        let llo_len = libtpu_rs_disassemble_executable_llo(exec, ptr::null_mut(), 0);
        assert!(llo_len > 0);
        let mut llo_buf = vec![0 as c_char; llo_len + 1];
        assert_eq!(
            libtpu_rs_disassemble_executable_llo(exec, llo_buf.as_mut_ptr(), llo_buf.len()),
            llo_len
        );

        let cd_bytes = libtpu_core::proto::encode_riegeli_record_container(
            &libtpu_core::proto::ProtoSchemaMessage::encode_proto(
                &libtpu_core::proto::CoreDumpProto::default(),
            ),
        );
        let ss_bytes = libtpu_core::proto::encode_riegeli_record_container(
            &libtpu_core::proto::ProtoSchemaMessage::encode_proto(
                &libtpu_core::proto::AllCoreStateSummariesProto::default(),
            ),
        );
        let cm_bytes = libtpu_core::proto::encode_riegeli_record_container(
            &libtpu_core::proto::ProtoSchemaMessage::encode_proto(
                &libtpu_core::proto::CompilerMetadataProto::default(),
            ),
        );
        let mut bad_riegeli = cd_bytes.clone();
        if let Some(b) = bad_riegeli.get_mut(48) {
            *b ^= 0xFF;
        }
        let mut diag_buf = [0 as c_char; 512];
        assert_eq!(
            libtpu_rs_read_core_dump(ptr::null(), 0, ptr::null_mut(), 0),
            0
        );
        assert_eq!(
            libtpu_rs_read_core_dump(bad_riegeli.as_ptr(), bad_riegeli.len(), ptr::null_mut(), 0),
            0
        );
        assert_eq!(
            libtpu_rs_read_core_dump(b"\xff\xff\xff".as_ptr(), 3, ptr::null_mut(), 0),
            0
        );
        assert!(
            libtpu_rs_read_core_dump(
                cd_bytes.as_ptr(),
                cd_bytes.len(),
                diag_buf.as_mut_ptr(),
                diag_buf.len()
            ) > 0
        );
        assert_eq!(
            libtpu_rs_read_stall_summaries(ptr::null(), 0, ptr::null_mut(), 0),
            0
        );
        assert_eq!(
            libtpu_rs_read_stall_summaries(
                bad_riegeli.as_ptr(),
                bad_riegeli.len(),
                ptr::null_mut(),
                0
            ),
            0
        );
        assert_eq!(
            libtpu_rs_read_stall_summaries(b"\xff\xff\xff".as_ptr(), 3, ptr::null_mut(), 0),
            0
        );
        assert!(
            libtpu_rs_read_stall_summaries(
                ss_bytes.as_ptr(),
                ss_bytes.len(),
                diag_buf.as_mut_ptr(),
                diag_buf.len()
            ) > 0
        );
        assert_eq!(
            libtpu_rs_read_compiler_metadata(ptr::null(), 0, ptr::null_mut(), 0),
            0
        );
        assert_eq!(
            libtpu_rs_read_compiler_metadata(
                bad_riegeli.as_ptr(),
                bad_riegeli.len(),
                ptr::null_mut(),
                0
            ),
            0
        );
        assert_eq!(
            libtpu_rs_read_compiler_metadata(b"\xff\xff\xff".as_ptr(), 3, ptr::null_mut(), 0),
            0
        );
        assert!(
            libtpu_rs_read_compiler_metadata(
                cm_bytes.as_ptr(),
                cm_bytes.len(),
                diag_buf.as_mut_ptr(),
                diag_buf.len()
            ) > 0
        );

        (*out_buf).inner.delete().ok();
        libtpu_rs_status_free(libtpu_rs_buffer_to_host(out_buf, host_out.as_mut_ptr(), 16));

        if let Ok(dyn_shape) =
            Shape::new(ElementType::F32, vec![4, 8], Some(vec![false, true]), None)
        {
            let dyn_addr = (*rs_client)
                .inner
                .hal
                .allocate_device_memory(
                    DeviceId(0),
                    libtpu_core::types::MemoryKind::DeviceHbm,
                    dyn_shape.on_device_byte_size(),
                )
                .unwrap_or(libtpu_core::types::DeviceAddress(0x7FFF_0000));
            let dyn_core_buf = libtpu_core::pjrt::PjrtCoreBuffer::new(
                DeviceId(0),
                libtpu_core::types::MemorySpaceId(0),
                dyn_shape,
                dyn_addr,
                std::sync::Arc::clone(&(*rs_client).inner.hal),
            );
            let dyn_buf = Box::into_raw(Box::new(PJRT_Buffer::new(
                dyn_core_buf,
                ptr::null_mut(),
                ptr::null_mut(),
            )));
            let mut dyn_args = crate::pjrt_types::PJRT_Buffer_DynamicDimensionIndices_Args {
                struct_size: size_of::<crate::pjrt_types::PJRT_Buffer_DynamicDimensionIndices_Args>(
                ),
                extension_start: ptr::null_mut(),
                buffer: dyn_buf,
                dynamic_dimension_indices: ptr::null(),
                num_dynamic_dimensions: 0,
            };
            assert!(
                PJRT_Buffer_DynamicDimensionIndices(ptr::addr_of_mut!(dyn_args).cast()).is_null()
            );
            assert_eq!(dyn_args.num_dynamic_dimensions, 1);
            assert!(!dyn_args.dynamic_dimension_indices.is_null());
            libtpu_rs_buffer_destroy(dyn_buf);
        }

        let mem0 = (*rs_client)
            .memory_ptrs
            .first()
            .copied()
            .unwrap_or(ptr::null_mut());
        let dims_arr: [i64; 2] = [2, 2];
        let err_msg = b"custom buffer error";
        let mut err_buf_args = crate::pjrt_types::PJRT_Client_CreateErrorBuffer_Args {
            struct_size: size_of::<crate::pjrt_types::PJRT_Client_CreateErrorBuffer_Args>(),
            extension_start: ptr::null_mut(),
            client: rs_client,
            dims: dims_arr.as_ptr(),
            num_dims: 2,
            element_type: 11,
            error_code: 13,
            error_message: err_msg.as_ptr().cast::<c_char>(),
            error_message_size: err_msg.len(),
            memory: mem0,
            layout: ptr::null(),
            device: ptr::null_mut(),
            reserved: 0,
            reserved1: 0,
            buffer: ptr::null_mut(),
        };
        assert!(PJRT_Client_CreateErrorBuffer(ptr::addr_of_mut!(err_buf_args).cast()).is_null());
        let mut ready_ev_args = crate::pjrt_types::PJRT_Buffer_ReadyEvent_Args {
            struct_size: size_of::<crate::pjrt_types::PJRT_Buffer_ReadyEvent_Args>(),
            extension_start: ptr::null_mut(),
            buffer: err_buf_args.buffer,
            event: ptr::null_mut(),
        };
        assert!(PJRT_Buffer_ReadyEvent(ptr::addr_of_mut!(ready_ev_args).cast()).is_null());
        let mut ev_err_args = crate::pjrt_types::PJRT_Event_Error_Args {
            struct_size: size_of::<crate::pjrt_types::PJRT_Event_Error_Args>(),
            extension_start: ptr::null_mut(),
            event: ready_ev_args.event,
        };
        let ev_err = PJRT_Event_Error(ptr::addr_of_mut!(ev_err_args).cast());
        assert!(!ev_err.is_null());
        let mut err_destroy = crate::pjrt_types::PJRT_Error_Destroy_Args {
            struct_size: size_of::<crate::pjrt_types::PJRT_Error_Destroy_Args>(),
            extension_start: ptr::null_mut(),
            error: ev_err,
        };
        PJRT_Error_Destroy(ptr::addr_of_mut!(err_destroy).cast());
        let mut ev_destroy = crate::pjrt_types::PJRT_Event_Destroy_Args {
            struct_size: size_of::<crate::pjrt_types::PJRT_Event_Destroy_Args>(),
            extension_start: ptr::null_mut(),
            event: ready_ev_args.event,
        };
        assert!(PJRT_Event_Destroy(ptr::addr_of_mut!(ev_destroy).cast()).is_null());
        libtpu_rs_buffer_destroy(err_buf_args.buffer);

        let mut alias_args = crate::pjrt_types::PJRT_Client_CreateAliasBuffer_Args {
            struct_size: size_of::<crate::pjrt_types::PJRT_Client_CreateAliasBuffer_Args>(),
            extension_start: ptr::null_mut(),
            client: rs_client,
            memory: ptr::null_mut(),
            dims: dims_arr.as_ptr(),
            num_dims: 2,
            element_type: 11,
            pad: 0,
            layout: ptr::null(),
            alias_buffer: ptr::null_mut(),
            fulfill_alias_buffer_cb: ptr::null_mut(),
        };
        assert!(PJRT_Client_CreateAliasBuffer(ptr::addr_of_mut!(alias_args).cast()).is_null());
        let mut fulfill_ok = crate::pjrt_types::PJRT_Client_FulfillAliasBuffer_Args {
            struct_size: size_of::<crate::pjrt_types::PJRT_Client_FulfillAliasBuffer_Args>(),
            extension_start: ptr::null_mut(),
            client: rs_client,
            buffer: b0,
            status_code: 0,
            pad: 0,
            error_message: ptr::null(),
            error_message_size: 0,
            fulfill_alias_buffer_cb: alias_args.fulfill_alias_buffer_cb,
        };
        assert!(PJRT_Client_FulfillAliasBuffer(ptr::addr_of_mut!(fulfill_ok).cast()).is_null());
        fulfill_ok.buffer = ptr::null_mut();
        assert!(PJRT_Client_FulfillAliasBuffer(ptr::addr_of_mut!(fulfill_ok).cast()).is_null());
        fulfill_ok.status_code = 13;
        assert!(PJRT_Client_FulfillAliasBuffer(ptr::addr_of_mut!(fulfill_ok).cast()).is_null());
        fulfill_ok.error_message = err_msg.as_ptr().cast::<c_char>();
        fulfill_ok.error_message_size = err_msg.len();
        assert!(PJRT_Client_FulfillAliasBuffer(ptr::addr_of_mut!(fulfill_ok).cast()).is_null());
        libtpu_rs_buffer_destroy(alias_args.alias_buffer);

        let proc_info = crate::pjrt_types::PJRT_ProcessInfo {
            struct_size: size_of::<crate::pjrt_types::PJRT_ProcessInfo>(),
            task_id: 0,
            state: 1,
            incarnation_id: 7,
            error_code: 0,
        };
        let mut proc_args = crate::pjrt_types::PJRT_Client_UpdateGlobalProcessInfo_Args {
            struct_size: size_of::<crate::pjrt_types::PJRT_Client_UpdateGlobalProcessInfo_Args>(),
            extension_start: ptr::null_mut(),
            client: rs_client,
            processes: ptr::null(),
            num_processes: 0,
        };
        assert!(PJRT_Client_UpdateGlobalProcessInfo(ptr::addr_of_mut!(proc_args).cast()).is_null());
        proc_args.processes = ptr::addr_of!(proc_info);
        proc_args.num_processes = 1;
        assert!(PJRT_Client_UpdateGlobalProcessInfo(ptr::addr_of_mut!(proc_args).cast()).is_null());

        let mut out_layout = crate::pjrt_types::PJRT_Buffer_MemoryLayout {
            struct_size: size_of::<crate::pjrt_types::PJRT_Buffer_MemoryLayout>(),
            extension_start: ptr::null_mut(),
            minor_to_major: ptr::null(),
            minor_to_major_size: 0,
            tile_dims: ptr::null(),
            tile_dim_sizes: ptr::null(),
        };
        let mut canon_args =
            crate::pjrt_types::PJRT_TopologyDescription_MakeCanonicalShapeForMemorySpace_Args {
                struct_size: size_of::<
                    crate::pjrt_types::PJRT_TopologyDescription_MakeCanonicalShapeForMemorySpace_Args,
                >(),
                extension_start: ptr::null_mut(),
                topology: (*rs_client).topology_ptr,
                dims: dims_arr.as_ptr(),
                num_dims: 2,
                element_type: 11,
                memory_space_kind: 0,
                layout: ptr::addr_of_mut!(out_layout),
                reserved: 0,
                reserved1: 0,
                reserved2: 0,
                reserved3: 0,
            };
        assert!(
            PJRT_TopologyDescription_MakeCanonicalShapeForMemorySpace(
                ptr::addr_of_mut!(canon_args).cast()
            )
            .is_null()
        );
        assert!(canon_args.reserved > 0);
        assert_eq!(out_layout.minor_to_major_size, 2);

        let mut raw_alias_args = crate::extensions::PJRT_RawBuffer_CreateViewOfDeviceBuffer_Args {
            struct_size: size_of::<crate::extensions::PJRT_RawBuffer_CreateViewOfDeviceBuffer_Args>(
            ),
            extension_start: ptr::null_mut(),
            buffer: b0.cast(),
            raw_buffer_out: ptr::null_mut(),
        };
        assert!(
            crate::extensions::PJRT_RawBuffer_CreateRawAliasOfBuffer(
                ptr::addr_of_mut!(raw_alias_args).cast()
            )
            .is_null()
        );
        let raw_buf_handle = raw_alias_args.raw_buffer_out;
        assert!(!raw_buf_handle.is_null());
        let mut raw_host_args = crate::extensions::PJRT_RawBuffer_GetHostPointer_Args {
            struct_size: size_of::<crate::extensions::PJRT_RawBuffer_GetHostPointer_Args>(),
            extension_start: ptr::null_mut(),
            raw_buffer: raw_buf_handle,
            host_pointer_out: ptr::null_mut(),
        };
        assert!(
            crate::extensions::PJRT_RawBuffer_GetHostPointer(
                ptr::addr_of_mut!(raw_host_args).cast()
            )
            .is_null()
        );
        let mut raw_size_args = crate::extensions::PJRT_RawBuffer_GetOnDeviceSizeInBytes_Args {
            struct_size: size_of::<crate::extensions::PJRT_RawBuffer_GetOnDeviceSizeInBytes_Args>(),
            extension_start: ptr::null_mut(),
            raw_buffer: raw_buf_handle,
            on_device_size_in_bytes: 0,
        };
        assert!(
            crate::extensions::PJRT_RawBuffer_GetOnDeviceSizeInBytes(
                ptr::addr_of_mut!(raw_size_args).cast()
            )
            .is_null()
        );
        assert!(raw_size_args.on_device_size_in_bytes > 0);
        let mut raw_mem_args = crate::extensions::PJRT_RawBuffer_GetMemorySpace_Args {
            struct_size: size_of::<crate::extensions::PJRT_RawBuffer_GetMemorySpace_Args>(),
            extension_start: ptr::null_mut(),
            raw_buffer: raw_buf_handle,
            memory_space_out: ptr::null_mut(),
        };
        assert!(
            crate::extensions::PJRT_RawBuffer_GetMemorySpace(
                ptr::addr_of_mut!(raw_mem_args).cast()
            )
            .is_null()
        );
        let mut raw_del_q = crate::extensions::PJRT_RawBuffer_Destroy_Args {
            struct_size: size_of::<crate::extensions::PJRT_RawBuffer_Destroy_Args>(),
            extension_start: ptr::null_mut(),
            raw_buffer: raw_buf_handle,
        };
        assert!(
            crate::extensions::PJRT_RawBuffer_Destroy(ptr::addr_of_mut!(raw_del_q).cast())
                .is_null()
        );

        let mut buf_layout_q = crate::extensions::PJRT_Layouts_PJRT_Buffer_MemoryLayout_Args {
            struct_size: size_of::<crate::extensions::PJRT_Layouts_PJRT_Buffer_MemoryLayout_Args>(),
            extension_start: ptr::null_mut(),
            buffer: b0.cast(),
            layout: ptr::null_mut(),
        };
        assert!(
            crate::extensions::PJRT_Layouts_Buffer_GetMemoryLayout(
                ptr::addr_of_mut!(buf_layout_q).cast()
            )
            .is_null()
        );
        assert!(!buf_layout_q.layout.is_null());
        let mut buf_layout_del = crate::extensions::PJRT_Layouts_MemoryLayout_Destroy_Args {
            struct_size: size_of::<crate::extensions::PJRT_Layouts_MemoryLayout_Destroy_Args>(),
            extension_start: ptr::null_mut(),
            layout: buf_layout_q.layout,
        };
        assert!(
            crate::extensions::PJRT_Layouts_MemoryLayout_Destroy(
                ptr::addr_of_mut!(buf_layout_del).cast()
            )
            .is_null()
        );

        let phase_prog = b"module @phase { stablehlo.add }";
        let mut phase_run = crate::extensions::PJRT_PhaseCompile_RunPhase_Args {
            struct_size: size_of::<crate::extensions::PJRT_PhaseCompile_RunPhase_Args>(),
            extension_start: ptr::null_mut(),
            phase_compiler: ptr::null_mut(),
            input_bytes: phase_prog.as_ptr().cast(),
            input_size: phase_prog.len(),
            phase_name: c"hlo_verification".as_ptr(),
            output_status: 0,
        };
        assert!(
            crate::extensions::PJRT_PhaseCompile_RunPhase(ptr::addr_of_mut!(phase_run).cast())
                .is_null()
        );
        assert!(phase_run.output_status >= 6);

        let comm_devs = [0_i32];
        let mut comm_create = crate::extensions::PJRT_Collectives_CreateCommunicator_Args {
            struct_size: size_of::<crate::extensions::PJRT_Collectives_CreateCommunicator_Args>(),
            extension_start: ptr::null_mut(),
            collectives: ptr::null_mut(),
            device_ids: comm_devs.as_ptr(),
            num_devices: 1,
            communicator: ptr::null_mut(),
        };
        assert!(
            crate::extensions::PJRT_Collectives_CreateCommunicator(
                ptr::addr_of_mut!(comm_create).cast()
            )
            .is_null()
        );
        let comm_handle = comm_create.communicator;
        let mut ag_args = crate::extensions::PJRT_Communicator_AllGather_Args {
            struct_size: size_of::<crate::extensions::PJRT_Communicator_AllGather_Args>(),
            extension_start: ptr::null_mut(),
            communicator: comm_handle,
            send_buffer: b0.cast(),
            recv_buffer: b1.cast(),
            count: 4,
            event: ptr::null_mut(),
        };
        assert!(
            crate::extensions::PJRT_Communicator_AllGather(ptr::addr_of_mut!(ag_args).cast())
                .is_null()
        );
        if !ag_args.event.is_null() {
            drop(Box::from_raw(ag_args.event));
        }
        let mut cp_args = crate::extensions::PJRT_Communicator_CollectivePermute_Args {
            struct_size: size_of::<crate::extensions::PJRT_Communicator_CollectivePermute_Args>(),
            extension_start: ptr::null_mut(),
            communicator: comm_handle,
            send_buffer: b0.cast(),
            recv_buffer: b1.cast(),
            target_ranks: ptr::null(),
            count: 4,
            event: ptr::null_mut(),
        };
        assert!(
            crate::extensions::PJRT_Communicator_AllToAll(ptr::addr_of_mut!(cp_args).cast())
                .is_null()
        );
        if !cp_args.event.is_null() {
            drop(Box::from_raw(cp_args.event));
            cp_args.event = ptr::null_mut();
        }
        assert!(
            crate::extensions::PJRT_Communicator_CollectivePermute(
                ptr::addr_of_mut!(cp_args).cast()
            )
            .is_null()
        );
        if !cp_args.event.is_null() {
            drop(Box::from_raw(cp_args.event));
        }
        let mut comm_del = crate::extensions::PJRT_Communicator_Destroy_Args {
            struct_size: size_of::<crate::extensions::PJRT_Communicator_Destroy_Args>(),
            extension_start: ptr::null_mut(),
            communicator: comm_handle,
        };
        assert!(
            crate::extensions::PJRT_Communicator_Destroy(ptr::addr_of_mut!(comm_del).cast())
                .is_null()
        );

        let xh_buf_arr = [b0];
        let mut xh_args = crate::extensions::PJRT_CrossHostTransfers_Args {
            struct_size: size_of::<crate::extensions::PJRT_CrossHostTransfers_Args>(),
            extension_start: ptr::null_mut(),
            client: rs_client.cast(),
            buffers: xh_buf_arr.as_ptr(),
            num_buffers: 1,
            transfer_key: 42,
            out_event: ptr::null_mut(),
        };
        assert!(
            crate::extensions::PJRT_CrossHostTransfers_CopyToRemoteDevice(
                ptr::addr_of_mut!(xh_args).cast()
            )
            .is_null()
        );
        assert!(!xh_args.out_event.is_null());
        let mut xh_ev_destroy = crate::pjrt_types::PJRT_Event_Destroy_Args {
            struct_size: size_of::<crate::pjrt_types::PJRT_Event_Destroy_Args>(),
            extension_start: ptr::null_mut(),
            event: xh_args.out_event,
        };
        assert!(PJRT_Event_Destroy(ptr::addr_of_mut!(xh_ev_destroy).cast()).is_null());

        let exec_inner = (*exec).executable_ptr;
        let mut meta_q = crate::extensions::PJRT_Metadata_Get_Args {
            struct_size: size_of::<crate::extensions::PJRT_Metadata_Get_Args>(),
            extension_start: ptr::null_mut(),
            executable: exec_inner.cast(),
            metadata_out: ptr::null_mut(),
        };
        assert!(
            crate::extensions::PJRT_ExecutableMetadata_Get(ptr::addr_of_mut!(meta_q).cast())
                .is_null()
        );
        assert!(!meta_q.metadata_out.is_null());
        let mut meta_del = crate::extensions::PJRT_Metadata_Destroy_Args {
            struct_size: size_of::<crate::extensions::PJRT_Metadata_Destroy_Args>(),
            extension_start: ptr::null_mut(),
            metadata: meta_q.metadata_out,
        };
        assert!(
            crate::extensions::PJRT_ExecutableMetadata_Destroy(ptr::addr_of_mut!(meta_del).cast())
                .is_null()
        );
        let mut exec_layouts_q = crate::extensions::PJRT_Layouts_PJRT_Executable_Layouts_Args {
            struct_size: size_of::<crate::extensions::PJRT_Layouts_PJRT_Executable_Layouts_Args>(),
            extension_start: ptr::null_mut(),
            executable: exec_inner.cast(),
            num_layouts: 0,
            layouts: ptr::null(),
        };
        assert!(
            crate::extensions::PJRT_Layouts_Executable_GetOutputLayouts(
                ptr::addr_of_mut!(exec_layouts_q).cast()
            )
            .is_null()
        );
        assert_eq!(exec_layouts_q.num_layouts, 1);
        assert!(!exec_layouts_q.layouts.is_null());

        let mut sh_args = crate::extensions::PJRT_Shardings_PJRT_Executable_Shardings_Args {
            struct_size: size_of::<crate::extensions::PJRT_Shardings_PJRT_Executable_Shardings_Args>(
            ),
            extension_start: ptr::null_mut(),
            executable: exec_inner.cast(),
            num_items: 0,
            shardings: ptr::null(),
            sharding_sizes: ptr::null(),
        };
        assert!(
            crate::extensions::PJRT_Shardings_ParameterShardings(ptr::addr_of_mut!(sh_args).cast())
                .is_null()
        );
        assert_eq!(sh_args.num_items, 2);
        assert!(
            crate::extensions::PJRT_Shardings_OutputShardings(ptr::addr_of_mut!(sh_args).cast())
                .is_null()
        );
        assert_eq!(sh_args.num_items, 1);

        let mut hlo_q = crate::extensions::PJRT_TpuExecutable_ProtoQuery_Args {
            struct_size: size_of::<crate::extensions::PJRT_TpuExecutable_ProtoQuery_Args>(),
            extension_start: ptr::null_mut(),
            executable: exec_inner.cast(),
            serialized_bytes: ptr::null(),
            serialized_bytes_size: 0,
            holder: ptr::null_mut(),
        };
        assert!(
            crate::extensions::PJRT_TpuExecutable_GetHloModuleWithConfig(
                ptr::addr_of_mut!(hlo_q).cast()
            )
            .is_null()
        );
        assert!(hlo_q.serialized_bytes_size > 0);
        if !hlo_q.holder.is_null() {
            drop(Box::from_raw(hlo_q.holder));
        }

        let mut cost_q = crate::extensions::PJRT_TpuExecutable_RunHloCostAnalysis_Args {
            struct_size: size_of::<crate::extensions::PJRT_TpuExecutable_RunHloCostAnalysis_Args>(),
            extension_start: ptr::null_mut(),
            executable: exec_inner.cast(),
            num_properties_out: 0,
        };
        assert!(
            crate::extensions::PJRT_TpuExecutable_RunHloCostAnalysis(
                ptr::addr_of_mut!(cost_q).cast()
            )
            .is_null()
        );
        assert!(cost_q.num_properties_out >= 1);

        let mut topo_q = crate::extensions::PJRT_TpuTopology_ScalarQuery_Args {
            struct_size: size_of::<crate::extensions::PJRT_TpuTopology_ScalarQuery_Args>(),
            extension_start: ptr::null_mut(),
            topology: (*rs_client).topology_ptr.cast(),
            out_value: 0,
        };
        assert!(
            crate::extensions::PJRT_TpuTopology_ProcessCount(ptr::addr_of_mut!(topo_q).cast())
                .is_null()
        );
        assert!(
            crate::extensions::PJRT_TpuTopology_ChipsPerProcess(ptr::addr_of_mut!(topo_q).cast())
                .is_null()
        );
        assert!(
            crate::extensions::PJRT_TpuTopology_CoreCountPerChip(ptr::addr_of_mut!(topo_q).cast())
                .is_null()
        );
        assert!(
            crate::extensions::PJRT_TpuTopology_ChipCount(ptr::addr_of_mut!(topo_q).cast())
                .is_null()
        );
        assert!(
            crate::extensions::PJRT_TpuTopology_CoreCount(ptr::addr_of_mut!(topo_q).cast())
                .is_null()
        );
        assert!(
            crate::extensions::PJRT_TpuTopology_CoreCountPerProcess(
                ptr::addr_of_mut!(topo_q).cast()
            )
            .is_null()
        );
        assert!(
            crate::extensions::PJRT_TpuTopology_GetDefaultPlatformConfig(
                ptr::addr_of_mut!(topo_q).cast()
            )
            .is_null()
        );
        let mut bounds_coords = [0_i32; 3];
        let mut bounds_q = crate::extensions::PJRT_TpuTopology_BoundsQuery_Args {
            struct_size: size_of::<crate::extensions::PJRT_TpuTopology_BoundsQuery_Args>(),
            extension_start: ptr::null_mut(),
            topology: (*rs_client).topology_ptr.cast(),
            coords_out: bounds_coords.as_mut_ptr(),
            num_coords: 0,
        };
        assert!(
            crate::extensions::PJRT_TpuTopology_ChipBounds(ptr::addr_of_mut!(bounds_q).cast())
                .is_null()
        );
        assert!(
            crate::extensions::PJRT_TpuTopology_ProcessBounds(ptr::addr_of_mut!(bounds_q).cast())
                .is_null()
        );

        let mut cb_counter = 0_usize;
        let drv_ev = Box::into_raw(Box::new(crate::tpu_driver_types::TpuEvent {
            event_id: 1,
            status: ptr::null_mut(),
        }));
        crate::legacy_tf_api::TpuDriver_AddCallback(
            ptr::null_mut(),
            drv_ev,
            Some(test_driver_cb),
            ptr::addr_of_mut!(cb_counter).cast(),
        );
        crate::legacy_tf_api::TpuDriver_AddCallback(
            ptr::null_mut(),
            ptr::null_mut(),
            Some(test_driver_cb),
            ptr::addr_of_mut!(cb_counter).cast(),
        );
        assert_eq!(cb_counter, 2);
        crate::legacy_tf_api::TpuDriver_FreeEvent(drv_ev);

        let nd_dims = [2_i64, 2_i64];
        let mut nd_out = vec![0_u8; 16];
        let nd_code = b"module @nd { stablehlo.add }";
        let st_nd_ok = libtpu_rs_compile_and_execute_nd(
            rs_client,
            0,
            c"mlir".as_ptr(),
            nd_code.as_ptr(),
            nd_code.len(),
            11,
            nd_dims.as_ptr(),
            2,
            in0.as_ptr(),
            in1.as_ptr(),
            16,
            nd_out.as_mut_ptr(),
        );
        assert_eq!(st_nd_ok.code, 0);
        libtpu_rs_status_free(libtpu_rs_compile_and_execute_nd(
            ptr::null_mut(),
            0,
            c"mlir".as_ptr(),
            nd_code.as_ptr(),
            nd_code.len(),
            11,
            nd_dims.as_ptr(),
            2,
            in0.as_ptr(),
            in1.as_ptr(),
            16,
            nd_out.as_mut_ptr(),
        ));
        libtpu_rs_status_free(libtpu_rs_compile_and_execute_nd(
            rs_client,
            0,
            c"mlir".as_ptr(),
            nd_code.as_ptr(),
            nd_code.len(),
            11,
            nd_dims.as_ptr(),
            2,
            in0.as_ptr(),
            ptr::null(),
            16,
            nd_out.as_mut_ptr(),
        ));
        libtpu_rs_status_free(libtpu_rs_compile_and_execute_nd(
            rs_client,
            0,
            ptr::null(),
            nd_code.as_ptr(),
            nd_code.len(),
            11,
            nd_dims.as_ptr(),
            2,
            in0.as_ptr(),
            in1.as_ptr(),
            16,
            nd_out.as_mut_ptr(),
        ));
        libtpu_rs_status_free(libtpu_rs_compile_and_execute_nd(
            rs_client,
            0,
            c"mlir".as_ptr(),
            nd_code.as_ptr(),
            nd_code.len(),
            11,
            nd_dims.as_ptr(),
            2,
            in0.as_ptr(),
            in1.as_ptr(),
            16,
            ptr::null_mut(),
        ));

        let reg_len = libtpu_rs_inspect_register_allocation(exec, ptr::null_mut(), 0);
        assert!(reg_len > 0);
        let mut reg_buf = vec![c_char::default(); reg_len + 1];
        assert_eq!(
            libtpu_rs_inspect_register_allocation(exec, reg_buf.as_mut_ptr(), reg_buf.len()),
            reg_len
        );
        let ba_len = libtpu_rs_executable_buffer_assignment_proto(exec, ptr::null_mut(), 0);
        assert!(ba_len > 0);
        let mut ba_buf = vec![0_u8; ba_len];
        assert_eq!(
            libtpu_rs_executable_buffer_assignment_proto(exec, ba_buf.as_mut_ptr(), ba_buf.len()),
            ba_len
        );
        assert!(
            <libtpu_core::proto::BufferAssignmentProto as libtpu_core::proto::ProtoSchemaMessage>::decode_proto(
                &ba_buf,
            )
            .is_ok()
        );
        libtpu_rs_buffer_destroy(out_buf);
        libtpu_rs_buffer_destroy(b0);
        libtpu_rs_buffer_destroy(b1);
        libtpu_rs_buffer_destroy(ptr::null_mut());
        libtpu_rs_executable_destroy(exec);
        libtpu_rs_executable_destroy(ptr::null_mut());
        libtpu_rs_client_destroy(rs_client);
        libtpu_rs_client_destroy(ptr::null_mut());

        assert_eq!(
            libtpu_rs_emit_proto_schema(ptr::null(), ptr::null_mut(), 0),
            0
        );
        assert_eq!(
            libtpu_rs_emit_proto_schema(c"nonexistent.Msg".as_ptr(), ptr::null_mut(), 0),
            0
        );
        let schema_len = libtpu_rs_emit_proto_schema(c"xla.TileProto".as_ptr(), ptr::null_mut(), 0);
        assert!(schema_len > 0);
        let mut schema_buf = vec![c_char::default(); schema_len + 1];
        assert_eq!(
            libtpu_rs_emit_proto_schema(c"xla.TileProto".as_ptr(), schema_buf.as_mut_ptr(), 0),
            schema_len
        );
        assert_eq!(
            libtpu_rs_emit_proto_schema(
                c"xla.TileProto".as_ptr(),
                schema_buf.as_mut_ptr(),
                schema_buf.len()
            ),
            schema_len
        );

        let coord_h = libtpu_rs_coordinator_create();
        assert!(!coord_h.is_null());
        libtpu_rs_status_free(libtpu_rs_coordinator_put_kv(
            ptr::null_mut(),
            c"k".as_ptr(),
            b"v".as_ptr(),
            1,
        ));
        libtpu_rs_status_free(libtpu_rs_coordinator_put_kv(
            coord_h,
            ptr::null(),
            b"v".as_ptr(),
            1,
        ));
        libtpu_rs_status_free(libtpu_rs_coordinator_put_kv(
            coord_h,
            c"k".as_ptr(),
            ptr::null(),
            1,
        ));
        assert_eq!(
            libtpu_rs_coordinator_put_kv(coord_h, c"empty".as_ptr(), ptr::null(), 0).code,
            0
        );
        assert_eq!(
            libtpu_rs_coordinator_put_kv(coord_h, c"k".as_ptr(), b"val123".as_ptr(), 6).code,
            0
        );
        assert_eq!(
            libtpu_rs_coordinator_get_kv(ptr::null(), c"k".as_ptr(), ptr::null_mut(), 0),
            0
        );
        assert_eq!(
            libtpu_rs_coordinator_get_kv(coord_h, ptr::null(), ptr::null_mut(), 0),
            0
        );
        assert_eq!(
            libtpu_rs_coordinator_get_kv(coord_h, c"missing".as_ptr(), ptr::null_mut(), 0),
            0
        );
        assert_eq!(
            libtpu_rs_coordinator_get_kv(coord_h, c"k".as_ptr(), ptr::null_mut(), 0),
            6
        );
        let mut kv_out = [0_u8; 6];
        assert_eq!(
            libtpu_rs_coordinator_get_kv(coord_h, c"k".as_ptr(), kv_out.as_mut_ptr(), 0),
            6
        );
        assert_eq!(
            libtpu_rs_coordinator_get_kv(coord_h, c"k".as_ptr(), kv_out.as_mut_ptr(), 6),
            6
        );
        assert_eq!(&kv_out, b"val123");
        libtpu_rs_coordinator_destroy(coord_h);
        libtpu_rs_coordinator_destroy(ptr::null_mut());
    }
}
