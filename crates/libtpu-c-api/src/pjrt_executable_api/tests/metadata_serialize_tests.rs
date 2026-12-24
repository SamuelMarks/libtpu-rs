//! Unit tests for `PJRT_Executable_*` queries, serialization, and `PJRT_LoadedExecutable_*`.
#![allow(clippy::similar_names)]
#![allow(clippy::too_many_lines)]

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

#[test]
#[allow(clippy::too_many_lines)]
fn test_pjrt_executable_and_loaded_executable_api() {
    // SAFETY: Testing PJRT executable and loaded executable entrypoints with a valid client and buffers.
    unsafe {
        drop(Box::from_raw(
            PJRT_LoadedExecutable_Execute(ptr::null_mut()),
        ));
        drop(Box::from_raw(
            PJRT_LoadedExecutable_Destroy(ptr::null_mut()),
        ));

        let mut create_args = PJRT_Client_Create_Args {
            struct_size: size_of::<PJRT_Client_Create_Args>(),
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
        assert!(PJRT_Client_Create(ptr::addr_of_mut!(create_args).cast()).is_null());
        let client = create_args.client;

        let mut look_args = PJRT_Client_LookupDevice_Args {
            struct_size: size_of::<PJRT_Client_LookupDevice_Args>(),
            extension_start: ptr::null_mut(),
            client,
            id: 0,
            pad: 0,
            device: ptr::null_mut(),
        };
        assert!(PJRT_Client_LookupDevice(ptr::addr_of_mut!(look_args).cast()).is_null());

        let code_bytes = b"module @test { stablehlo.add }";
        let fmt_bytes = b"mlir";
        let prog = PJRT_Program {
            struct_size: size_of::<PJRT_Program>(),
            extension_start: ptr::null_mut(),
            code: code_bytes.as_ptr().cast(),
            code_size: code_bytes.len(),
            format: fmt_bytes.as_ptr().cast(),
            format_size: fmt_bytes.len(),
        };
        let mut comp_args = PJRT_Client_Compile_Args {
            struct_size: size_of::<PJRT_Client_Compile_Args>(),
            extension_start: ptr::null_mut(),
            client,
            program: ptr::addr_of!(prog),
            compile_options: ptr::null(),
            compile_options_size: 0,
            executable: ptr::null_mut(),
        };
        assert!(PJRT_Client_Compile(ptr::addr_of_mut!(comp_args).cast()).is_null());

        let host_floats = [1.0_f32, 2.0, 3.0, 4.0];
        let dims_arr = [4_i64];
        let mut h2d_args = PJRT_Client_BufferFromHostBuffer_Args {
            struct_size: size_of::<PJRT_Client_BufferFromHostBuffer_Args>(),
            extension_start: ptr::null_mut(),
            client,
            data: host_floats.as_ptr().cast(),
            element_type: 11,
            pad0: 0,
            dims: dims_arr.as_ptr(),
            num_dims: 1,
            byte_strides: ptr::null(),
            num_byte_strides: 0,
            host_buffer_semantics: 0,
            pad1: 0,
            device: look_args.device,
            memory: ptr::null_mut(),
            device_layout: ptr::null(),
            done_with_host_buffer: ptr::null_mut(),
            out_buffer: ptr::null_mut(),
        };
        assert!(PJRT_Client_BufferFromHostBuffer(ptr::addr_of_mut!(h2d_args).cast()).is_null());
        let buf_in = h2d_args.out_buffer;
        h2d_args.out_buffer = ptr::null_mut();
        assert!(PJRT_Client_BufferFromHostBuffer(ptr::addr_of_mut!(h2d_args).cast()).is_null());
        let buf_in2 = h2d_args.out_buffer;

        let exec0 = (*comp_args.executable).executable_ptr;
        let mut ex_name = crate::pjrt_types::PJRT_Executable_Name_Args {
            struct_size: size_of::<crate::pjrt_types::PJRT_Executable_Name_Args>(),
            extension_start: ptr::null_mut(),
            executable: exec0,
            executable_name: ptr::null(),
            executable_name_size: 0,
        };
        assert!(PJRT_Executable_Name(ptr::addr_of_mut!(ex_name).cast()).is_null());
        assert!(ex_name.executable_name_size > 0);

        let mut ex_rep = crate::pjrt_types::PJRT_Executable_NumReplicas_Args {
            struct_size: size_of::<crate::pjrt_types::PJRT_Executable_NumReplicas_Args>(),
            extension_start: ptr::null_mut(),
            executable: exec0,
            num_replicas: 0,
        };
        assert!(PJRT_Executable_NumReplicas(ptr::addr_of_mut!(ex_rep).cast()).is_null());
        assert_eq!(ex_rep.num_replicas, 1);

        let mut ex_part = crate::pjrt_types::PJRT_Executable_NumPartitions_Args {
            struct_size: size_of::<crate::pjrt_types::PJRT_Executable_NumPartitions_Args>(),
            extension_start: ptr::null_mut(),
            executable: exec0,
            num_partitions: 0,
        };
        assert!(PJRT_Executable_NumPartitions(ptr::addr_of_mut!(ex_part).cast()).is_null());
        assert_eq!(ex_part.num_partitions, 1);

        let mut ex_outs = crate::pjrt_types::PJRT_Executable_NumOutputs_Args {
            struct_size: size_of::<crate::pjrt_types::PJRT_Executable_NumOutputs_Args>(),
            extension_start: ptr::null_mut(),
            executable: exec0,
            num_outputs: 0,
        };
        assert!(PJRT_Executable_NumOutputs(ptr::addr_of_mut!(ex_outs).cast()).is_null());
        assert_eq!(ex_outs.num_outputs, 1);

        let mut ex_code_sz = crate::pjrt_types::PJRT_Executable_SizeOfGeneratedCodeInBytes_Args {
            struct_size: size_of::<
                crate::pjrt_types::PJRT_Executable_SizeOfGeneratedCodeInBytes_Args,
            >(),
            extension_start: ptr::null_mut(),
            executable: exec0,
            size_in_bytes: 0,
        };
        assert!(
            PJRT_Executable_SizeOfGeneratedCodeInBytes(ptr::addr_of_mut!(ex_code_sz).cast())
                .is_null()
        );
        assert!(ex_code_sz.size_in_bytes >= 256);

        let mut ex_cost = crate::pjrt_types::PJRT_Executable_GetCostAnalysis_Args {
            struct_size: size_of::<crate::pjrt_types::PJRT_Executable_GetCostAnalysis_Args>(),
            extension_start: ptr::null_mut(),
            executable: exec0,
            num_properties: 0,
            properties: ptr::null(),
        };
        assert!(PJRT_Executable_GetCostAnalysis(ptr::addr_of_mut!(ex_cost).cast()).is_null());
        assert_eq!(ex_cost.num_properties, 3);

        let mut ex_omk = crate::pjrt_types::PJRT_Executable_OutputMemoryKinds_Args {
            struct_size: size_of::<crate::pjrt_types::PJRT_Executable_OutputMemoryKinds_Args>(),
            extension_start: ptr::null_mut(),
            executable: exec0,
            num_outputs: 0,
            memory_kinds: ptr::null(),
            memory_kind_sizes: ptr::null(),
        };
        assert!(PJRT_Executable_OutputMemoryKinds(ptr::addr_of_mut!(ex_omk).cast()).is_null());
        assert_eq!(ex_omk.num_outputs, 1);

        let mut ex_opt = crate::pjrt_types::PJRT_Executable_OptimizedProgram_Args {
            struct_size: size_of::<crate::pjrt_types::PJRT_Executable_OptimizedProgram_Args>(),
            extension_start: ptr::null_mut(),
            executable: exec0,
            program: ptr::null_mut(),
        };
        assert!(PJRT_Executable_OptimizedProgram(ptr::addr_of_mut!(ex_opt).cast()).is_null());
        let mut opt_prog = PJRT_Program {
            struct_size: size_of::<PJRT_Program>(),
            extension_start: ptr::null_mut(),
            code: ptr::null(),
            code_size: 0,
            format: ptr::null(),
            format_size: 0,
        };
        ex_opt.program = ptr::addr_of_mut!(opt_prog);
        assert!(PJRT_Executable_OptimizedProgram(ptr::addr_of_mut!(ex_opt).cast()).is_null());
        assert!(opt_prog.code_size > 0);
        let req_opt_size = opt_prog.code_size;
        let mut opt_prog_buf = vec![0_u8; req_opt_size + 64];
        opt_prog.code = opt_prog_buf.as_mut_ptr().cast();
        opt_prog.code_size = 1;
        drop(Box::from_raw(PJRT_Executable_OptimizedProgram(
            ptr::addr_of_mut!(ex_opt).cast(),
        )));
        opt_prog.code_size = opt_prog_buf.len();
        assert!(PJRT_Executable_OptimizedProgram(ptr::addr_of_mut!(ex_opt).cast()).is_null());
        assert_eq!(opt_prog.code_size, req_opt_size);
        {
            use libtpu_core::proto::ProtoSchemaMessage as _;
            let decoded_opt = libtpu_core::proto::HloModuleProtoWithConfig::decode_proto(
                opt_prog_buf.get(..req_opt_size).unwrap_or_default(),
            );
            assert!(decoded_opt.is_ok());
        }

        let mut ex_ser = crate::pjrt_types::PJRT_Executable_Serialize_Args {
            struct_size: size_of::<crate::pjrt_types::PJRT_Executable_Serialize_Args>(),
            extension_start: ptr::null_mut(),
            executable: exec0,
            serialized_bytes: ptr::null(),
            serialized_bytes_size: 0,
            serialized_executable: ptr::null_mut(),
            serialized_executable_deleter: None,
        };
        assert!(PJRT_Executable_Serialize(ptr::addr_of_mut!(ex_ser).cast()).is_null());
        assert!(ex_ser.serialized_bytes_size > 0);

        let mut ex_oet = crate::pjrt_types::PJRT_Executable_OutputElementTypes_Args {
            struct_size: size_of::<crate::pjrt_types::PJRT_Executable_OutputElementTypes_Args>(),
            extension_start: ptr::null_mut(),
            executable: exec0,
            output_types: ptr::null(),
            num_output_types: 0,
        };
        assert!(PJRT_Executable_OutputElementTypes(ptr::addr_of_mut!(ex_oet).cast()).is_null());
        assert_eq!(ex_oet.num_output_types, 1);

        let mut ex_odim = crate::pjrt_types::PJRT_Executable_OutputDimensions_Args {
            struct_size: size_of::<crate::pjrt_types::PJRT_Executable_OutputDimensions_Args>(),
            extension_start: ptr::null_mut(),
            executable: exec0,
            num_outputs: 0,
            dims: ptr::null(),
            dim_sizes: ptr::null(),
        };
        assert!(PJRT_Executable_OutputDimensions(ptr::addr_of_mut!(ex_odim).cast()).is_null());
        assert_eq!(ex_odim.num_outputs, 1);

        let mut ex_fp = crate::pjrt_types::PJRT_Executable_Fingerprint_Args {
            struct_size: size_of::<crate::pjrt_types::PJRT_Executable_Fingerprint_Args>(),
            extension_start: ptr::null_mut(),
            executable: exec0,
            executable_fingerprint: ptr::null(),
            executable_fingerprint_size: 0,
        };
        assert!(PJRT_Executable_Fingerprint(ptr::addr_of_mut!(ex_fp).cast()).is_null());
        assert_eq!(ex_fp.executable_fingerprint_size, 32);

        let mut ex_cms = crate::pjrt_types::PJRT_Executable_GetCompiledMemoryStats_Args {
            struct_size: size_of::<crate::pjrt_types::PJRT_Executable_GetCompiledMemoryStats_Args>(
            ),
            extension_start: ptr::null_mut(),
            executable: exec0,
            generated_code_size_in_bytes: 0,
            argument_size_in_bytes: 0,
            output_size_in_bytes: 0,
            alias_size_in_bytes: 0,
            temp_size_in_bytes: 0,
            host_generated_code_size_in_bytes: 0,
            host_argument_size_in_bytes: 0,
            host_output_size_in_bytes: 0,
            host_alias_size_in_bytes: 0,
            host_temp_size_in_bytes: 0,
            peak_memory_in_bytes: 0,
        };
        assert!(PJRT_Executable_GetCompiledMemoryStats(ptr::addr_of_mut!(ex_cms).cast()).is_null());
        assert!(ex_cms.generated_code_size_in_bytes >= 256);

        let mut ex_gco = crate::pjrt_types::PJRT_Executable_GetCompileOptions_Args {
            struct_size: size_of::<crate::pjrt_types::PJRT_Executable_GetCompileOptions_Args>(),
            extension_start: ptr::null_mut(),
            executable: exec0,
            serialized_bytes: ptr::null(),
            serialized_bytes_size: 0,
            serialized_compile_options: ptr::null_mut(),
            serialized_compile_options_deleter: None,
        };
        assert!(PJRT_Executable_GetCompileOptions(ptr::addr_of_mut!(ex_gco).cast()).is_null());

        let mut ex_pmk = crate::pjrt_types::PJRT_Executable_ParameterMemoryKinds_Args {
            struct_size: size_of::<crate::pjrt_types::PJRT_Executable_ParameterMemoryKinds_Args>(),
            extension_start: ptr::null_mut(),
            executable: exec0,
            num_parameters: 0,
            memory_kinds: ptr::null(),
            memory_kind_sizes: ptr::null(),
        };
        assert!(PJRT_Executable_ParameterMemoryKinds(ptr::addr_of_mut!(ex_pmk).cast()).is_null());

        let mut ex_del_noop = crate::pjrt_types::PJRT_Executable_Destroy_Args {
            struct_size: size_of::<crate::pjrt_types::PJRT_Executable_Destroy_Args>(),
            extension_start: ptr::null_mut(),
            executable: exec0,
        };
        assert!(PJRT_Executable_Destroy(ptr::addr_of_mut!(ex_del_noop).cast()).is_null());

        let loaded0 = comp_args.executable;
        let mut le_get = crate::pjrt_types::PJRT_LoadedExecutable_GetExecutable_Args {
            struct_size: size_of::<crate::pjrt_types::PJRT_LoadedExecutable_GetExecutable_Args>(),
            extension_start: ptr::null_mut(),
            loaded_executable: loaded0,
            executable: ptr::null_mut(),
        };
        assert!(PJRT_LoadedExecutable_GetExecutable(ptr::addr_of_mut!(le_get).cast()).is_null());
        assert_eq!(le_get.executable, exec0);

        let mut le_devs = crate::pjrt_types::PJRT_LoadedExecutable_AddressableDevices_Args {
            struct_size: size_of::<crate::pjrt_types::PJRT_LoadedExecutable_AddressableDevices_Args>(
            ),
            extension_start: ptr::null_mut(),
            executable: loaded0,
            addressable_devices: ptr::null(),
            num_addressable_devices: 0,
        };
        assert!(
            PJRT_LoadedExecutable_AddressableDevices(ptr::addr_of_mut!(le_devs).cast()).is_null()
        );
        assert_eq!(le_devs.num_addressable_devices, 4);

        let mut le_isdel = crate::pjrt_types::PJRT_LoadedExecutable_IsDeleted_Args {
            struct_size: size_of::<crate::pjrt_types::PJRT_LoadedExecutable_IsDeleted_Args>(),
            extension_start: ptr::null_mut(),
            executable: loaded0,
            is_deleted: true,
            pad: [0; 7],
        };
        assert!(PJRT_LoadedExecutable_IsDeleted(ptr::addr_of_mut!(le_isdel).cast()).is_null());
        assert!(!le_isdel.is_deleted);

        let mut le_fp = crate::pjrt_types::PJRT_LoadedExecutable_Fingerprint_Args {
            struct_size: size_of::<crate::pjrt_types::PJRT_LoadedExecutable_Fingerprint_Args>(),
            extension_start: ptr::null_mut(),
            executable: loaded0,
            executable_fingerprint: ptr::null(),
            executable_fingerprint_size: 0,
        };
        assert!(PJRT_LoadedExecutable_Fingerprint(ptr::addr_of_mut!(le_fp).cast()).is_null());
        assert_eq!(le_fp.executable_fingerprint_size, 32);

        let mut le_da = crate::pjrt_types::PJRT_LoadedExecutable_GetDeviceAssignment_Args {
            struct_size: size_of::<crate::pjrt_types::PJRT_LoadedExecutable_GetDeviceAssignment_Args>(
            ),
            extension_start: ptr::null_mut(),
            executable: loaded0,
            serialized_bytes: ptr::null(),
            serialized_bytes_size: 0,
            serialized_device_assignment: ptr::null_mut(),
            serialized_device_assignment_deleter: None,
        };
        assert!(
            PJRT_LoadedExecutable_GetDeviceAssignment(ptr::addr_of_mut!(le_da).cast()).is_null()
        );
        assert!(le_da.serialized_bytes_size > 0);

        let mut le_lids =
            crate::pjrt_types::PJRT_LoadedExecutable_AddressableDeviceLogicalIds_Args {
                struct_size: size_of::<
                    crate::pjrt_types::PJRT_LoadedExecutable_AddressableDeviceLogicalIds_Args,
                >(),
                extension_start: ptr::null_mut(),
                executable: loaded0,
                addressable_device_logical_ids: ptr::null(),
                num_addressable_device_logical_ids: 0,
            };
        assert!(
            PJRT_LoadedExecutable_AddressableDeviceLogicalIds(ptr::addr_of_mut!(le_lids).cast())
                .is_null()
        );
        assert_eq!(le_lids.num_addressable_device_logical_ids, 4);

        let mut deser_args = crate::pjrt_types::PJRT_Executable_DeserializeAndLoad_Args {
            struct_size: size_of::<crate::pjrt_types::PJRT_Executable_DeserializeAndLoad_Args>(),
            extension_start: ptr::null_mut(),
            client,
            serialized_executable: ex_ser.serialized_bytes,
            serialized_executable_size: ex_ser.serialized_bytes_size,
            loaded_executable: ptr::null_mut(),
            overridden_serialized_compile_options: ptr::null(),
            overridden_serialized_compile_options_size: 0,
        };
        assert!(PJRT_Executable_DeserializeAndLoad(ptr::addr_of_mut!(deser_args).cast()).is_null());
        assert!(!deser_args.loaded_executable.is_null());
        libtpu_rs_executable_destroy(deser_args.loaded_executable);

        if let Some(del) = ex_ser.serialized_executable_deleter {
            del(ex_ser.serialized_executable.cast());
        }
        if let Some(del) = ex_gco.serialized_compile_options_deleter {
            del(ex_gco.serialized_compile_options.cast());
        }
        if let Some(del) = le_da.serialized_device_assignment_deleter {
            del(le_da.serialized_device_assignment.cast());
        }

        deser_args.serialized_executable = ptr::null();
        deser_args.serialized_executable_size = 0;
        deser_args.loaded_executable = ptr::null_mut();
        assert!(PJRT_Executable_DeserializeAndLoad(ptr::addr_of_mut!(deser_args).cast()).is_null());
        libtpu_rs_executable_destroy(deser_args.loaded_executable);
        deser_args.serialized_executable = c"bad".as_ptr();
        deser_args.serialized_executable_size = 3;
        deser_args.loaded_executable = ptr::null_mut();
        drop(Box::from_raw(PJRT_Executable_DeserializeAndLoad(
            ptr::addr_of_mut!(deser_args).cast(),
        )));
        drop(Box::from_raw(PJRT_Executable_DeserializeAndLoad(
            ptr::null_mut(),
        )));

        let dev0_inputs: [*const PJRT_Buffer; 2] = [buf_in, buf_in2];
        let dev0_inputs_ptr: *const *const PJRT_Buffer = dev0_inputs.as_ptr();
        let mut out_buf_ptr: *mut PJRT_Buffer = ptr::null_mut();
        let dev0_outputs_ptr: *mut *mut PJRT_Buffer = ptr::addr_of_mut!(out_buf_ptr);
        let mut exec_vtable_args = crate::pjrt_types::PJRT_LoadedExecutable_Execute_Args {
            struct_size: size_of::<crate::pjrt_types::PJRT_LoadedExecutable_Execute_Args>(),
            extension_start: ptr::null_mut(),
            executable: comp_args.executable,
            options: ptr::null(),
            argument_lists: ptr::addr_of!(dev0_inputs_ptr),
            num_devices: 1,
            num_args: 2,
            output_lists: ptr::addr_of!(dev0_outputs_ptr),
            device_complete_events: ptr::null_mut(),
            execute_device: ptr::null_mut(),
        };
        assert!(
            PJRT_LoadedExecutable_Execute(ptr::addr_of_mut!(exec_vtable_args).cast()).is_null()
        );
        assert!(!out_buf_ptr.is_null());

        // Test execute_device (portable single-device execution) and device_complete_events
        let mut single_out_ptr: *mut PJRT_Buffer = ptr::null_mut();
        let single_outputs_ptr: *mut *mut PJRT_Buffer = ptr::addr_of_mut!(single_out_ptr);
        let mut complete_ev: *mut crate::pjrt_types::PJRT_Event = ptr::null_mut();
        let mut exec_dev_args = crate::pjrt_types::PJRT_LoadedExecutable_Execute_Args {
            struct_size: size_of::<crate::pjrt_types::PJRT_LoadedExecutable_Execute_Args>(),
            extension_start: ptr::null_mut(),
            executable: comp_args.executable,
            options: ptr::null(),
            argument_lists: ptr::addr_of!(dev0_inputs_ptr),
            num_devices: 1,
            num_args: 0,
            output_lists: ptr::addr_of!(single_outputs_ptr),
            device_complete_events: ptr::addr_of_mut!(complete_ev),
            execute_device: (*buf_in).device_ptr,
        };
        assert!(PJRT_LoadedExecutable_Execute(ptr::addr_of_mut!(exec_dev_args).cast()).is_null());
        assert!(!single_out_ptr.is_null());
        assert!(!complete_ev.is_null());
        libtpu_rs_buffer_destroy(single_out_ptr);
        drop(Box::from_raw(complete_ev));

        // Also test device_complete_events on multi-device path
        let mut multi_out_ptr: *mut PJRT_Buffer = ptr::null_mut();
        let multi_outputs_ptr: *mut *mut PJRT_Buffer = ptr::addr_of_mut!(multi_out_ptr);
        let mut multi_ev: *mut crate::pjrt_types::PJRT_Event = ptr::null_mut();
        exec_vtable_args.output_lists = ptr::addr_of!(multi_outputs_ptr);
        exec_vtable_args.device_complete_events = ptr::addr_of_mut!(multi_ev);
        assert!(
            PJRT_LoadedExecutable_Execute(ptr::addr_of_mut!(exec_vtable_args).cast()).is_null()
        );
        assert!(!multi_out_ptr.is_null());
        assert!(!multi_ev.is_null());
        libtpu_rs_buffer_destroy(multi_out_ptr);
        drop(Box::from_raw(multi_ev));
        exec_vtable_args.output_lists = ptr::addr_of!(dev0_outputs_ptr);
        exec_vtable_args.device_complete_events = ptr::null_mut();
        exec_vtable_args.num_devices = 99;
        drop(Box::from_raw(PJRT_LoadedExecutable_Execute(
            ptr::addr_of_mut!(exec_vtable_args).cast(),
        )));
        exec_vtable_args.num_devices = 1;

        let mut d2h_size_args = PJRT_Buffer_ToHostBuffer_Args {
            struct_size: size_of::<PJRT_Buffer_ToHostBuffer_Args>(),
            extension_start: ptr::null_mut(),
            src: out_buf_ptr,
            host_layout: ptr::null(),
            dst: ptr::null_mut(),
            dst_size: 0,
            event: ptr::null_mut(),
        };
        assert!(PJRT_Buffer_ToHostBuffer(ptr::addr_of_mut!(d2h_size_args).cast()).is_null());
        assert_eq!(d2h_size_args.dst_size, 16);

        let mut out_floats = [0.0_f32; 4];
        d2h_size_args.dst = out_floats.as_mut_ptr().cast();
        assert!(PJRT_Buffer_ToHostBuffer(ptr::addr_of_mut!(d2h_size_args).cast()).is_null());
        assert_eq!(out_floats, [2.0, 4.0, 6.0, 8.0]);

        let mut b_del_call = PJRT_Buffer_Delete_Args {
            struct_size: size_of::<PJRT_Buffer_Delete_Args>(),
            extension_start: ptr::null_mut(),
            buffer: out_buf_ptr,
        };
        assert!(PJRT_Buffer_Delete(ptr::addr_of_mut!(b_del_call).cast()).is_null());
        let mut b_is_del_call = PJRT_Buffer_IsDeleted_Args {
            struct_size: size_of::<PJRT_Buffer_IsDeleted_Args>(),
            extension_start: ptr::null_mut(),
            buffer: out_buf_ptr,
            is_deleted: false,
            pad: [0; 7],
        };
        assert!(PJRT_Buffer_IsDeleted(ptr::addr_of_mut!(b_is_del_call).cast()).is_null());
        assert!(b_is_del_call.is_deleted);

        drop(Box::from_raw(PJRT_Buffer_ToHostBuffer(
            ptr::addr_of_mut!(d2h_size_args).cast(),
        )));
        let deleted_inputs: [*const PJRT_Buffer; 2] = [out_buf_ptr, buf_in2];
        let deleted_inputs_ptr: *const *const PJRT_Buffer = deleted_inputs.as_ptr();
        exec_vtable_args.argument_lists = ptr::addr_of!(deleted_inputs_ptr);
        drop(Box::from_raw(PJRT_LoadedExecutable_Execute(
            ptr::addr_of_mut!(exec_vtable_args).cast(),
        )));

        let mut le_del_call = crate::pjrt_types::PJRT_LoadedExecutable_Delete_Args {
            struct_size: size_of::<crate::pjrt_types::PJRT_LoadedExecutable_Delete_Args>(),
            extension_start: ptr::null_mut(),
            executable: comp_args.executable,
        };
        assert!(PJRT_LoadedExecutable_Delete(ptr::addr_of_mut!(le_del_call).cast()).is_null());
        let mut le_is_del_call = crate::pjrt_types::PJRT_LoadedExecutable_IsDeleted_Args {
            struct_size: size_of::<crate::pjrt_types::PJRT_LoadedExecutable_IsDeleted_Args>(),
            extension_start: ptr::null_mut(),
            executable: comp_args.executable,
            is_deleted: false,
            pad: [0; 7],
        };
        assert!(
            PJRT_LoadedExecutable_IsDeleted(ptr::addr_of_mut!(le_is_del_call).cast()).is_null()
        );
        assert!(le_is_del_call.is_deleted);

        for b_del in [buf_in, buf_in2, out_buf_ptr] {
            let mut del_b_args = PJRT_Buffer_Destroy_Args {
                struct_size: size_of::<PJRT_Buffer_Destroy_Args>(),
                extension_start: ptr::null_mut(),
                buffer: b_del,
            };
            assert!(PJRT_Buffer_Destroy(ptr::addr_of_mut!(del_b_args).cast()).is_null());
        }

        let mut del_exec_args = PJRT_LoadedExecutable_Destroy_Args {
            struct_size: size_of::<PJRT_LoadedExecutable_Destroy_Args>(),
            extension_start: ptr::null_mut(),
            executable: comp_args.executable,
        };
        assert!(PJRT_LoadedExecutable_Destroy(ptr::addr_of_mut!(del_exec_args).cast()).is_null());

        let mut destroy_client_args = PJRT_Client_Destroy_Args {
            struct_size: size_of::<PJRT_Client_Destroy_Args>(),
            extension_start: ptr::null_mut(),
            client,
        };
        assert!(PJRT_Client_Destroy(ptr::addr_of_mut!(destroy_client_args).cast()).is_null());
    }
}
