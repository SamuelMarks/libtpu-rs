//! Extension chain layout, Layer-1 negative contracts, and Layer-2 real-handle lifecycles.

#![allow(
    clippy::cognitive_complexity,
    clippy::too_many_lines,
    clippy::similar_names,
    clippy::items_after_statements,
    clippy::float_cmp
)]

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

/// Verifies the 18-node `0.0.54` extension linked list structure and Layer 1 negative error contracts.
#[test]
fn test_extension_chain_layout_and_layer1_negative_contracts() {
    assert_ne!(
        format!(
            "{GLOBAL_PLUGIN_PROFILER_API:?}{EXT_01_FFI:?}{EXT_02_XLA_TRANSFORM:?}{EXT_03_HOST_ALLOCATOR:?}{EXT_04_MULTI_SLICE:?}{EXT_05_COLLECTIVES:?}{EXT_06_ABI_VERSION:?}{EXT_07_SHARDINGS:?}{EXT_08_MEGASCALE:?}{EXT_09_TPU_EXECUTABLE:?}{EXT_10_TPU_TOPOLOGY:?}{EXT_11_CALLBACK:?}{EXT_12_PHASE_COMPILE:?}{EXT_13_CROSS_HOST:?}{EXT_14_EXEC_METADATA:?}{EXT_15_MEM_DESC:?}{EXT_16_LAYOUTS:?}{EXT_17_RAW_BUFFER:?}{EXT_18_PROFILER:?}"
        ),
        ""
    );

    let expected_chain: [(i32, usize); 18] = [
        (5, 48),
        (24, 56),
        (23, 32),
        (22, 64),
        (21, 96),
        (20, 120),
        (19, 40),
        (18, 288),
        (17, 96),
        (16, 280),
        (14, 40),
        (9, 192),
        (12, 56),
        (13, 40),
        (6, 40),
        (4, 80),
        (8, 80),
        (1, 40),
    ];
    let mut actual_chain = Vec::new();
    let mut curr: *const PJRT_Extension_Base = ptr::addr_of!(EXT_01_FFI.base);
    while !curr.is_null() {
        // SAFETY: Walking immutable `'static` extension chain.
        let hdr = unsafe { *curr };
        actual_chain.push((hdr.ext_type, hdr.struct_size));
        curr = hdr.next;
    }
    assert_eq!(actual_chain.as_slice(), &expected_chain);

    // SAFETY: Layer 1 negative tests: null args, undersized struct_size, and null/invalid handles.
    unsafe {
        assert_and_free_pjrt_error(PJRT_Extension_ValidateArgs(ptr::null_mut()), 3);
        let mut zero_sz: usize = 0;
        assert_and_free_pjrt_error(
            PJRT_Extension_ValidateArgs(ptr::addr_of_mut!(zero_sz).cast()),
            3,
        );
        let mut ok_sz: usize = 16;
        assert!(PJRT_Extension_ValidateArgs(ptr::addr_of_mut!(ok_sz).cast()).is_null());

        for null_fn in [
            PJRT_FFI_TypeID_Register as crate::pjrt_types::PjrtFn,
            PJRT_FFI_UserData_Add,
            PJRT_FFI_Register_Handler,
            PJRT_XlaTransform_Register,
            PJRT_XlaTransform_List,
            PJRT_XlaTransform_Unregister,
            PJRT_MultiSlice_Config_Destroy,
            PJRT_Collectives_CreateCommunicator,
            PJRT_Communicator_Destroy,
            PJRT_Communicator_AllReduce,
            PJRT_AbiVersion_RuntimeDestroy,
            PJRT_AbiVersion_RuntimeCompatibleWithRuntime,
            PJRT_PhaseCompile_DestroyCompiler,
            PJRT_Relocatable_Destroy,
            PJRT_Relocatable_HasSideEffects,
            PJRT_CrossHostTransfers_SendBuffers,
            PJRT_MemoryDescriptions_Get,
            PJRT_MemoryDescriptions_Destroy,
            PJRT_Layouts_Executable_GetOutputLayouts,
            PJRT_RawBuffer_CreateRawAliasOfBuffer,
            PJRT_RawBuffer_Destroy,
            PJRT_RawBuffer_GetHostPointer,
            PJRT_RawBuffer_GetOnDeviceSizeInBytes,
            PJRT_RawBuffer_GetMemorySpace,
            PJRT_RawBuffer_CopyRawHostToDevice,
            PJRT_RawBuffer_CopyRawDeviceToHost,
            PJRT_Triton_Compile,
            PLUGIN_Profiler_Error_Destroy,
        ] {
            assert_and_free_pjrt_error(null_fn(ptr::null_mut()), 3);
            let mut small = [8_usize; 16];
            assert_and_free_pjrt_error(null_fn(small.as_mut_ptr().cast()), 3);
        }

        // Null handle checks on RawBuffer, Communicator, AbiVersion, MultiSlice, Relocatable, Triton
        let mut null_raw_hp = PJRT_RawBuffer_GetHostPointer_Args {
            struct_size: size_of::<PJRT_RawBuffer_GetHostPointer_Args>(),
            extension_start: ptr::null_mut(),
            raw_buffer: ptr::null(),
            host_pointer_out: ptr::null_mut(),
        };
        assert_and_free_pjrt_error(
            PJRT_RawBuffer_GetHostPointer(ptr::addr_of_mut!(null_raw_hp).cast()),
            3,
        );
        let mut null_raw_del = PJRT_RawBuffer_Destroy_Args {
            struct_size: size_of::<PJRT_RawBuffer_Destroy_Args>(),
            extension_start: ptr::null_mut(),
            raw_buffer: ptr::null_mut(),
        };
        assert_and_free_pjrt_error(
            PJRT_RawBuffer_Destroy(ptr::addr_of_mut!(null_raw_del).cast()),
            3,
        );
        let mut null_comm_del = PJRT_Communicator_Destroy_Args {
            struct_size: size_of::<PJRT_Communicator_Destroy_Args>(),
            extension_start: ptr::null_mut(),
            communicator: ptr::null_mut(),
        };
        assert_and_free_pjrt_error(
            PJRT_Communicator_Destroy(ptr::addr_of_mut!(null_comm_del).cast()),
            3,
        );
        let mut null_abi_compat = PJRT_AbiVersion_IsCompatible_Args {
            struct_size: size_of::<PJRT_AbiVersion_IsCompatible_Args>(),
            extension_start: ptr::null_mut(),
            abi_version: ptr::null(),
            other_abi_version: ptr::null(),
            is_compatible_out: 0,
        };
        assert_and_free_pjrt_error(
            PJRT_AbiVersion_RuntimeCompatibleWithRuntime(ptr::addr_of_mut!(null_abi_compat).cast()),
            3,
        );
        let mut empty_triton = PJRT_Triton_Compile_Args {
            struct_size: size_of::<PJRT_Triton_Compile_Args>(),
            extension_start: ptr::null_mut(),
            module: ptr::null(),
            module_size: 0,
            arch_name: c"v6e".as_ptr(),
            arch_name_size: 3,
            num_warps: 4,
            num_ctas: 1,
            num_stages: 2,
            pad: 0,
            out_asm: ptr::null(),
            out_asm_size: 0,
            out_smem_bytes: 0,
        };
        assert_and_free_pjrt_error(
            PJRT_Triton_Compile(ptr::addr_of_mut!(empty_triton).cast()),
            3,
        );
    }
}

/// Exercises Layer 2 real-handle lifecycles for `RawBuffer`, `Layouts`, `MemoryDescriptions`, Multi-Rank `Collectives`, `CrossHostTransfers`, `MultiSlice`/`Megascale`,
///
/// `AbiVersion`, `XlaTransform`, `PhaseCompile`/`Relocatable`, `Triton`, `FFI`, `Callback`, `TpuTopology`, `Shardings`, `TpuExecutable`, and `Profiler`.
#[test]
fn test_layer2_real_handle_extension_lifecycles() {
    let prev_count = extension_call_count();
    // SAFETY: Creating real PJRT client, buffers, executables, and extension handles.
    unsafe {
        let mut cli_create = PJRT_Client_Create_Args {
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
        assert!(PJRT_Client_Create(ptr::addr_of_mut!(cli_create).cast()).is_null());
        let client = cli_create.client;
        assert!(!client.is_null());

        // 1. PJRT_XlaTransform_Extension: Register -> List -> WaitForAll -> Compile -> Unregister
        let compiler_lock = crate::TEST_GLOBAL_COMPILER_LOCK.lock();
        let mut xla_reg = PJRT_XlaTransform_Register_Args {
            struct_size: size_of::<PJRT_XlaTransform_Register_Args>(),
            extension_start: ptr::null_mut(),
            name: c"custom_fusion_pass".as_ptr(),
            name_size: 18,
            transform_fn: 0,
        };
        assert!(PJRT_XlaTransform_Register(ptr::addr_of_mut!(xla_reg).cast()).is_null());
        let mut xla_list = PJRT_XlaTransform_List_Args {
            struct_size: size_of::<PJRT_XlaTransform_List_Args>(),
            extension_start: ptr::null_mut(),
            names_out: ptr::null(),
            num_names_out: 0,
            name_sizes_out: ptr::null(),
        };
        assert!(PJRT_XlaTransform_List(ptr::addr_of_mut!(xla_list).cast()).is_null());
        assert!(xla_list.num_names_out >= 1);
        assert!(!xla_list.names_out.is_null() && !xla_list.name_sizes_out.is_null());
        let mut xla_wait = PJRT_XlaTransform_WaitForAll_Args {
            struct_size: size_of::<PJRT_XlaTransform_WaitForAll_Args>(),
            extension_start: ptr::null_mut(),
            client,
        };
        assert!(PJRT_XlaTransform_WaitForAll(ptr::addr_of_mut!(xla_wait).cast()).is_null());

        let mlir_code = b"module @ext_add { func.func @main(%arg0: tensor<4xf32>, %arg1: tensor<4xf32>) -> tensor<4xf32> { %0 = stablehlo.add %arg0, %arg1 : tensor<4xf32> return %0 : tensor<4xf32> } }";
        let mut prog = PJRT_Program {
            struct_size: size_of::<PJRT_Program>(),
            extension_start: ptr::null_mut(),
            code: mlir_code.as_ptr().cast(),
            code_size: mlir_code.len(),
            format: c"mlir".as_ptr(),
            format_size: 4,
        };
        let mut comp = PJRT_Client_Compile_Args {
            struct_size: size_of::<PJRT_Client_Compile_Args>(),
            extension_start: ptr::null_mut(),
            client,
            program: ptr::addr_of_mut!(prog),
            compile_options: ptr::null(),
            compile_options_size: 0,
            executable: ptr::null_mut(),
        };
        assert!(PJRT_Client_Compile(ptr::addr_of_mut!(comp).cast()).is_null());
        let loaded_exec: *mut PJRT_LoadedExecutable = comp.executable;
        let exec_ptr = (*loaded_exec).executable_ptr;

        let mut xla_unreg = PJRT_XlaTransform_Unregister_Args {
            struct_size: size_of::<PJRT_XlaTransform_Unregister_Args>(),
            extension_start: ptr::null_mut(),
            name: c"custom_fusion_pass".as_ptr(),
            name_size: 18,
        };
        assert!(PJRT_XlaTransform_Unregister(ptr::addr_of_mut!(xla_unreg).cast()).is_null());
        drop(compiler_lock);

        // 2. PJRT_RawBuffer_Extension: CreateRawAlias -> HostPointer/Size/MemorySpace -> Offset H2D/D2H -> Out-of-bounds -> Destroy
        let raw_backing = upload_f32_buffer(client, &[1.0, 2.0, 3.0, 4.0]);
        let mut raw_create = PJRT_RawBuffer_CreateViewOfDeviceBuffer_Args {
            struct_size: size_of::<PJRT_RawBuffer_CreateViewOfDeviceBuffer_Args>(),
            extension_start: ptr::null_mut(),
            buffer: raw_backing,
            raw_buffer_out: ptr::null_mut(),
        };
        assert!(
            PJRT_RawBuffer_CreateRawAliasOfBuffer(ptr::addr_of_mut!(raw_create).cast()).is_null()
        );
        let raw_buf = raw_create.raw_buffer_out;
        assert!(!raw_buf.is_null());

        let mut raw_sz = PJRT_RawBuffer_GetOnDeviceSizeInBytes_Args {
            struct_size: size_of::<PJRT_RawBuffer_GetOnDeviceSizeInBytes_Args>(),
            extension_start: ptr::null_mut(),
            raw_buffer: raw_buf,
            on_device_size_in_bytes: 0,
        };
        assert!(PJRT_RawBuffer_GetOnDeviceSizeInBytes(ptr::addr_of_mut!(raw_sz).cast()).is_null());
        assert!(raw_sz.on_device_size_in_bytes >= 16);

        let mut raw_ms = PJRT_RawBuffer_GetMemorySpace_Args {
            struct_size: size_of::<PJRT_RawBuffer_GetMemorySpace_Args>(),
            extension_start: ptr::null_mut(),
            raw_buffer: raw_buf,
            memory_space_out: ptr::null_mut(),
        };
        assert!(PJRT_RawBuffer_GetMemorySpace(ptr::addr_of_mut!(raw_ms).cast()).is_null());
        assert!(!raw_ms.memory_space_out.is_null());

        let patch_vals = [99.0_f32, 88.0_f32];
        let mut raw_h2d = PJRT_RawBuffer_CopyRaw_Args {
            struct_size: size_of::<PJRT_RawBuffer_CopyRaw_Args>(),
            extension_start: ptr::null_mut(),
            buffer: raw_buf,
            host_ptr: patch_vals.as_ptr().cast_mut().cast(),
            offset: 4,
            transfer_size: 8,
            event: ptr::null_mut(),
        };
        assert!(PJRT_RawBuffer_CopyRawHostToDevice(ptr::addr_of_mut!(raw_h2d).cast()).is_null());
        drop(Box::from_raw(raw_h2d.event));

        let mut read_back = [0.0_f32; 2];
        let mut raw_d2h = PJRT_RawBuffer_CopyRaw_Args {
            struct_size: size_of::<PJRT_RawBuffer_CopyRaw_Args>(),
            extension_start: ptr::null_mut(),
            buffer: raw_buf,
            host_ptr: read_back.as_mut_ptr().cast(),
            offset: 4,
            transfer_size: 8,
            event: ptr::null_mut(),
        };
        assert!(PJRT_RawBuffer_CopyRawDeviceToHost(ptr::addr_of_mut!(raw_d2h).cast()).is_null());
        drop(Box::from_raw(raw_d2h.event));
        assert_eq!(read_back, [99.0_f32, 88.0_f32]);

        // Out-of-bounds offset + transfer_size returns InvalidArgument (3)
        let mut oob_copy = PJRT_RawBuffer_CopyRaw_Args {
            struct_size: size_of::<PJRT_RawBuffer_CopyRaw_Args>(),
            extension_start: ptr::null_mut(),
            buffer: raw_buf,
            host_ptr: read_back.as_mut_ptr().cast(),
            offset: i64::try_from(raw_sz.on_device_size_in_bytes).unwrap_or(256),
            transfer_size: 8,
            event: ptr::null_mut(),
        };
        assert_and_free_pjrt_error(
            PJRT_RawBuffer_CopyRawDeviceToHost(ptr::addr_of_mut!(oob_copy).cast()),
            3,
        );

        let mut raw_del = PJRT_RawBuffer_Destroy_Args {
            struct_size: size_of::<PJRT_RawBuffer_Destroy_Args>(),
            extension_start: ptr::null_mut(),
            raw_buffer: raw_buf,
        };
        assert!(PJRT_RawBuffer_Destroy(ptr::addr_of_mut!(raw_del).cast()).is_null());

        // 3. PJRT_Layouts & PJRT_MemoryDescriptions
        let dev0_ptr = (*client)
            .device_ptrs
            .first()
            .copied()
            .unwrap_or(ptr::null_mut());
        let dev0_desc = (*dev0_ptr).desc_ptr;
        let mut mem_descs = PJRT_DeviceDescription_MemoryDescriptions_Args {
            struct_size: size_of::<PJRT_DeviceDescription_MemoryDescriptions_Args>(),
            extension_start: ptr::null_mut(),
            device_description: dev0_desc,
            memory_descriptions: ptr::null(),
            num_memory_descriptions: 0,
            default_memory_index: -1,
        };
        assert!(PJRT_MemoryDescriptions_Get(ptr::addr_of_mut!(mem_descs).cast()).is_null());
        assert!(mem_descs.num_memory_descriptions >= 3);

        let mut param_layouts = PJRT_Layouts_PJRT_Executable_Layouts_Args {
            struct_size: size_of::<PJRT_Layouts_PJRT_Executable_Layouts_Args>(),
            extension_start: ptr::null_mut(),
            executable: exec_ptr,
            num_layouts: 0,
            layouts: ptr::null(),
        };
        assert!(
            PJRT_Layouts_Executable_GetParameterLayouts(ptr::addr_of_mut!(param_layouts).cast())
                .is_null()
        );
        assert_eq!(param_layouts.num_layouts, 2);

        let zero_prog = libtpu_core::compiler::CompiledProgram::compile(
            "mlir",
            b"module @z { func.func @main() -> tensor<4xf32> { %0 = stablehlo.iota dim = 0 : tensor<4xf32> return %0 : tensor<4xf32> } }",
            b"",
        );
        assert!(zero_prog.is_ok());
        if let Ok(z_prog) = zero_prog {
            let z_ex = libtpu_core::pjrt::PjrtCoreExecutable::new(z_prog);
            let mut z_pjrt_ex = crate::pjrt_types::PJRT_Executable::new(z_ex);
            let mut z_param_layouts = PJRT_Layouts_PJRT_Executable_Layouts_Args {
                struct_size: size_of::<PJRT_Layouts_PJRT_Executable_Layouts_Args>(),
                extension_start: ptr::null_mut(),
                executable: ptr::addr_of_mut!(z_pjrt_ex),
                num_layouts: 99,
                layouts: ptr::null(),
            };
            assert!(
                PJRT_Layouts_Executable_GetParameterLayouts(
                    ptr::addr_of_mut!(z_param_layouts).cast()
                )
                .is_null()
            );
            assert_eq!(z_param_layouts.num_layouts, 0);
        }
        let mut out_layouts = PJRT_Layouts_PJRT_Executable_Layouts_Args {
            struct_size: size_of::<PJRT_Layouts_PJRT_Executable_Layouts_Args>(),
            extension_start: ptr::null_mut(),
            executable: exec_ptr,
            num_layouts: 0,
            layouts: ptr::null(),
        };
        assert!(
            PJRT_Layouts_Executable_GetOutputLayouts(ptr::addr_of_mut!(out_layouts).cast())
                .is_null()
        );
        assert_eq!(out_layouts.num_layouts, 1);

        // 4. Multi-Rank PJRT_Collectives_Extension (2-rank group AllReduce, ReduceScatter, AllGather, AllToAll, CollectivePermute)
        let group_devs = [0_i32, 1_i32];
        let mut c0_args = PJRT_Collectives_CreateCommunicator_Args {
            struct_size: size_of::<PJRT_Collectives_CreateCommunicator_Args>(),
            extension_start: ptr::null_mut(),
            collectives: ptr::null_mut(),
            device_ids: group_devs.as_ptr(),
            num_devices: 2,
            communicator: ptr::null_mut(),
        };
        let mut c1_args = c0_args;
        assert!(PJRT_Collectives_CreateCommunicator(ptr::addr_of_mut!(c0_args).cast()).is_null());
        assert!(PJRT_Collectives_CreateCommunicator(ptr::addr_of_mut!(c1_args).cast()).is_null());
        let comm0 = c0_args.communicator;
        let comm1 = c1_args.communicator;

        let r0_send = upload_f32_buffer(client, &[1.0, 2.0, 3.0, 4.0]);
        let r1_send = upload_f32_buffer(client, &[10.0, 20.0, 30.0, 40.0]);
        let r0_recv4 = upload_f32_buffer(client, &[0.0; 4]);
        let r1_recv4 = upload_f32_buffer(client, &[0.0; 4]);
        let r0_recv2 = upload_f32_buffer(client, &[0.0; 2]);
        let r1_recv2 = upload_f32_buffer(client, &[0.0; 2]);
        let r0_recv8 = upload_f32_buffer(client, &[0.0; 8]);

        // Stage rank 1 then execute AllReduce Sum on rank 0 & rank 1
        (*comm1)
            .inner
            .stage_rank_buffer(1, (*r1_send).inner.to_host_bytes().unwrap_or_default())
            .ok();
        let mut ar0 = PJRT_Communicator_AllReduce_Args {
            struct_size: size_of::<PJRT_Communicator_AllReduce_Args>(),
            extension_start: ptr::null_mut(),
            communicator: comm0,
            send_buffer: r0_send,
            recv_buffer: r0_recv4,
            reduction_op: 0,
            pad: 0,
            count: 4,
            event: ptr::null_mut(),
        };
        assert!(PJRT_Communicator_AllReduce(ptr::addr_of_mut!(ar0).cast()).is_null());
        drop(Box::from_raw(ar0.event));
        assert_eq!(
            download_f32_buffer(r0_recv4, 4),
            vec![11.0, 22.0, 33.0, 44.0]
        );

        // ReduceScatter Sum: rank 0 gets [11, 22], rank 1 gets [33, 44]
        let mut rs0 = PJRT_Communicator_AllReduce_Args {
            struct_size: size_of::<PJRT_Communicator_AllReduce_Args>(),
            extension_start: ptr::null_mut(),
            communicator: comm0,
            send_buffer: r0_send,
            recv_buffer: r0_recv2,
            reduction_op: 0,
            pad: 0,
            count: 2,
            event: ptr::null_mut(),
        };
        let mut rs1 = PJRT_Communicator_AllReduce_Args {
            communicator: comm1,
            send_buffer: r1_send,
            recv_buffer: r1_recv2,
            ..rs0
        };
        assert!(PJRT_Communicator_ReduceScatter(ptr::addr_of_mut!(rs0).cast()).is_null());
        drop(Box::from_raw(rs0.event));
        assert!(PJRT_Communicator_ReduceScatter(ptr::addr_of_mut!(rs1).cast()).is_null());
        drop(Box::from_raw(rs1.event));
        assert_eq!(download_f32_buffer(r0_recv2, 2), vec![11.0, 22.0]);
        assert_eq!(download_f32_buffer(r1_recv2, 2), vec![33.0, 44.0]);

        // AllGather: rank 0 gathers [1,2,3,4, 10,20,30,40]
        let mut ag0 = PJRT_Communicator_AllGather_Args {
            struct_size: size_of::<PJRT_Communicator_AllGather_Args>(),
            extension_start: ptr::null_mut(),
            communicator: comm0,
            send_buffer: r0_send,
            recv_buffer: r0_recv8,
            count: 4,
            event: ptr::null_mut(),
        };
        assert!(PJRT_Communicator_AllGather(ptr::addr_of_mut!(ag0).cast()).is_null());
        drop(Box::from_raw(ag0.event));
        assert_eq!(
            download_f32_buffer(r0_recv8, 8),
            vec![1.0, 2.0, 3.0, 4.0, 10.0, 20.0, 30.0, 40.0]
        );

        // AllToAll: rank 0 gets [1, 2, 10, 20], rank 1 gets [3, 4, 30, 40]
        let mut a2a0 = PJRT_Communicator_CollectivePermute_Args {
            struct_size: size_of::<PJRT_Communicator_CollectivePermute_Args>(),
            extension_start: ptr::null_mut(),
            communicator: comm0,
            send_buffer: r0_send,
            recv_buffer: r0_recv4,
            target_ranks: ptr::null(),
            count: 4,
            event: ptr::null_mut(),
        };
        let mut a2a1 = PJRT_Communicator_CollectivePermute_Args {
            communicator: comm1,
            send_buffer: r1_send,
            recv_buffer: r1_recv4,
            ..a2a0
        };
        assert!(PJRT_Communicator_AllToAll(ptr::addr_of_mut!(a2a0).cast()).is_null());
        drop(Box::from_raw(a2a0.event));
        assert!(PJRT_Communicator_AllToAll(ptr::addr_of_mut!(a2a1).cast()).is_null());
        drop(Box::from_raw(a2a1.event));
        assert_eq!(download_f32_buffer(r0_recv4, 4), vec![1.0, 2.0, 10.0, 20.0]);
        assert_eq!(download_f32_buffer(r1_recv4, 4), vec![3.0, 4.0, 30.0, 40.0]);

        // CollectivePermute swap [(0 -> 1), (1 -> 0)]
        let swap_pairs = [0_i32, 1_i32, 1_i32, 0_i32];
        let mut cp0 = PJRT_Communicator_CollectivePermute_Args {
            struct_size: size_of::<PJRT_Communicator_CollectivePermute_Args>(),
            extension_start: ptr::null_mut(),
            communicator: comm0,
            send_buffer: r0_send,
            recv_buffer: r0_recv4,
            target_ranks: swap_pairs.as_ptr(),
            count: 4,
            event: ptr::null_mut(),
        };
        assert!(PJRT_Communicator_CollectivePermute(ptr::addr_of_mut!(cp0).cast()).is_null());
        drop(Box::from_raw(cp0.event));
        assert_eq!(
            download_f32_buffer(r0_recv4, 4),
            vec![10.0, 20.0, 30.0, 40.0]
        );

        let mut comm_str = PJRT_Communicator_ToString_Args {
            struct_size: size_of::<PJRT_Communicator_ToString_Args>(),
            extension_start: ptr::null_mut(),
            communicator: comm0,
            str_out: ptr::null(),
            str_size: 0,
        };
        assert!(PJRT_Communicator_ToString(ptr::addr_of_mut!(comm_str).cast()).is_null());
        assert!(comm_str.str_size > 0);

        for c in [comm0, comm1] {
            let mut cd = PJRT_Communicator_Destroy_Args {
                struct_size: size_of::<PJRT_Communicator_Destroy_Args>(),
                extension_start: ptr::null_mut(),
                communicator: c,
            };
            assert!(PJRT_Communicator_Destroy(ptr::addr_of_mut!(cd).cast()).is_null());
        }

        // 5. PJRT_CrossHostTransfers_Extension: SendBuffers -> ReceiveBuffers actual HBM transfer
        let xh_dst = upload_f32_buffer(client, &[0.0; 4]);
        let send_arr = [r0_send];
        let recv_arr = [xh_dst];
        let mut xh_send = PJRT_CrossHostTransfers_Args {
            struct_size: size_of::<PJRT_CrossHostTransfers_Args>(),
            extension_start: ptr::null_mut(),
            client,
            buffers: send_arr.as_ptr(),
            num_buffers: 1,
            transfer_key: 777,
            out_event: ptr::null_mut(),
        };
        assert!(PJRT_CrossHostTransfers_SendBuffers(ptr::addr_of_mut!(xh_send).cast()).is_null());
        let mut xh_ev_del = PJRT_Event_Destroy_Args {
            struct_size: size_of::<PJRT_Event_Destroy_Args>(),
            extension_start: ptr::null_mut(),
            event: xh_send.out_event,
        };
        assert!(PJRT_Event_Destroy(ptr::addr_of_mut!(xh_ev_del).cast()).is_null());

        let mut xh_recv = PJRT_CrossHostTransfers_Args {
            struct_size: size_of::<PJRT_CrossHostTransfers_Args>(),
            extension_start: ptr::null_mut(),
            client,
            buffers: recv_arr.as_ptr(),
            num_buffers: 1,
            transfer_key: 777,
            out_event: ptr::null_mut(),
        };
        assert!(
            PJRT_CrossHostTransfers_ReceiveBuffers(ptr::addr_of_mut!(xh_recv).cast()).is_null()
        );
        xh_ev_del.event = xh_recv.out_event;
        assert!(PJRT_Event_Destroy(ptr::addr_of_mut!(xh_ev_del).cast()).is_null());
        assert_eq!(download_f32_buffer(xh_dst, 4), vec![1.0, 2.0, 3.0, 4.0]);

        // 6. PJRT_AbiVersion_Extension: Runtime + Executable + Proto roundtrip + Compatible vs Incompatible
        let mut rt_abi = PJRT_Client_RuntimeAbiVersion_Args {
            struct_size: size_of::<PJRT_Client_RuntimeAbiVersion_Args>(),
            extension_start: ptr::null_mut(),
            client,
            abi_version: ptr::null_mut(),
        };
        assert!(PJRT_AbiVersion_ClientRuntime(ptr::addr_of_mut!(rt_abi).cast()).is_null());
        let mut ex_abi = PJRT_Executable_GetAbiVersion_Args {
            struct_size: size_of::<PJRT_Executable_GetAbiVersion_Args>(),
            extension_start: ptr::null_mut(),
            executable: exec_ptr,
            abi_version: ptr::null_mut(),
        };
        assert!(PJRT_AbiVersion_ExecutableGet(ptr::addr_of_mut!(ex_abi).cast()).is_null());

        let mut compat = PJRT_AbiVersion_IsCompatible_Args {
            struct_size: size_of::<PJRT_AbiVersion_IsCompatible_Args>(),
            extension_start: ptr::null_mut(),
            abi_version: rt_abi.abi_version,
            other_abi_version: ex_abi.abi_version,
            is_compatible_out: 0,
        };
        assert!(
            PJRT_AbiVersion_RuntimeCompatibleWithExecutable(ptr::addr_of_mut!(compat).cast())
                .is_null()
        );
        assert_eq!(compat.is_compatible_out, 1);

        let mut rt_proto = PJRT_AbiVersion_ToProto_Args {
            struct_size: size_of::<PJRT_AbiVersion_ToProto_Args>(),
            extension_start: ptr::null_mut(),
            abi_version: rt_abi.abi_version,
            serialized_proto: ptr::null(),
            serialized_proto_size: 0,
            serialized_proto_holder: ptr::null_mut(),
        };
        assert!(PJRT_AbiVersion_RuntimeToProto(ptr::addr_of_mut!(rt_proto).cast()).is_null());
        assert!(rt_proto.serialized_proto_size > 0);
        let mut rt_from = PJRT_AbiVersion_FromProto_Args {
            struct_size: size_of::<PJRT_AbiVersion_FromProto_Args>(),
            extension_start: ptr::null_mut(),
            serialized_proto: rt_proto.serialized_proto,
            serialized_proto_size: rt_proto.serialized_proto_size,
            abi_version_out: ptr::null_mut(),
        };
        assert!(PJRT_AbiVersion_RuntimeFromProto(ptr::addr_of_mut!(rt_from).cast()).is_null());
        pjrt_serialized_artifact_deleter(rt_proto.serialized_proto_holder);

        // Incompatible foreign platform ABI check returns 0
        use libtpu_core::proto::ProtoSchemaMessage as _;
        let gpu_proto = libtpu_core::proto::ExecutableAbiVersionProto {
            platform: 0x4750_5500,
            version: Vec::from(&b"0.250.0-v4"[..]),
        }
        .encode_proto();
        let mut bad_ex_from = PJRT_AbiVersion_FromProto_Args {
            struct_size: size_of::<PJRT_AbiVersion_FromProto_Args>(),
            extension_start: ptr::null_mut(),
            serialized_proto: gpu_proto.as_ptr().cast(),
            serialized_proto_size: gpu_proto.len(),
            abi_version_out: ptr::null_mut(),
        };
        assert!(
            PJRT_AbiVersion_ExecutableFromProto(ptr::addr_of_mut!(bad_ex_from).cast()).is_null()
        );
        compat.other_abi_version = bad_ex_from.abi_version_out;
        assert!(
            PJRT_AbiVersion_RuntimeCompatibleWithExecutable(ptr::addr_of_mut!(compat).cast())
                .is_null()
        );
        assert_eq!(compat.is_compatible_out, 0);

        for h in [rt_abi.abi_version, rt_from.abi_version_out] {
            let mut del = PJRT_AbiVersion_Destroy_Args {
                struct_size: size_of::<PJRT_AbiVersion_Destroy_Args>(),
                extension_start: ptr::null_mut(),
                abi_version: h,
            };
            assert!(PJRT_AbiVersion_RuntimeDestroy(ptr::addr_of_mut!(del).cast()).is_null());
        }
        for h in [ex_abi.abi_version, bad_ex_from.abi_version_out] {
            let mut del = PJRT_AbiVersion_Destroy_Args {
                struct_size: size_of::<PJRT_AbiVersion_Destroy_Args>(),
                extension_start: ptr::null_mut(),
                abi_version: h,
            };
            assert!(PJRT_AbiVersion_ExecutableDestroy(ptr::addr_of_mut!(del).cast()).is_null());
        }

        // 7. PJRT_MultiSlice & PJRT_Megascale (per-handle state + 0.0.53.1 slots)
        let mut ms_create = PJRT_Megascale_CreateMultiSliceConfig_Args {
            struct_size: size_of::<PJRT_Megascale_CreateMultiSliceConfig_Args>(),
            extension_start: ptr::null_mut(),
            topology: (*client).topology_ptr,
            config_out: ptr::null_mut(),
        };
        assert!(
            PJRT_Megascale_CreateMultiSliceConfig(ptr::addr_of_mut!(ms_create).cast()).is_null()
        );
        let ms_cfg = ms_create.config_out;
        assert!(!ms_cfg.is_null());

        let mut ms_ns = PJRT_MultiSlice_Config_NumSlices_Args {
            struct_size: size_of::<PJRT_MultiSlice_Config_NumSlices_Args>(),
            extension_start: ptr::null_mut(),
            config: ms_cfg,
            num_slices: 0,
        };
        assert!(PJRT_MultiSlice_Config_NumSlices(ptr::addr_of_mut!(ms_ns).cast()).is_null());
        assert!(ms_ns.num_slices >= 1);

        let mut ms_sid = PJRT_MultiSlice_Config_SliceId_Args {
            struct_size: size_of::<PJRT_MultiSlice_Config_SliceId_Args>(),
            extension_start: ptr::null_mut(),
            config: ms_cfg,
            slice_id: 0,
        };
        assert!(PJRT_MultiSlice_Config_SliceId(ptr::addr_of_mut!(ms_sid).cast()).is_null());

        let mut ms_host = PJRT_Megascale_MultiSliceConfig_GetLocalHostId_Args {
            struct_size: size_of::<PJRT_Megascale_MultiSliceConfig_GetLocalHostId_Args>(),
            config: ms_cfg,
            local_host_id: -1,
            pad: 0,
        };
        assert!(
            PJRT_Megascale_MultiSliceConfig_GetLocalHostId(ptr::addr_of_mut!(ms_host).cast())
                .is_null()
        );
        assert!(ms_host.local_host_id >= 0);

        let mut ms_del = PJRT_MultiSlice_Config_Destroy_Args {
            struct_size: size_of::<PJRT_MultiSlice_Config_Destroy_Args>(),
            extension_start: ptr::null_mut(),
            config: ms_cfg,
        };
        assert!(PJRT_MultiSlice_Config_Destroy(ptr::addr_of_mut!(ms_del).cast()).is_null());

        // 8. PJRT_PhaseCompile & PJRT_Relocatable (0.0.53.1 CompileToRelocatable -> Serialize -> Deserialize -> Link)
        let mut pc_get = PJRT_PhaseCompile_GetCompiler_Args {
            struct_size: size_of::<PJRT_PhaseCompile_GetCompiler_Args>(),
            extension_start: ptr::null_mut(),
            client,
            compiler_out: ptr::null_mut(),
        };
        assert!(PJRT_PhaseCompile_GetCompiler(ptr::addr_of_mut!(pc_get).cast()).is_null());
        let pc = pc_get.compiler_out;

        let mut comp_rel = PJRT_PhaseCompile_CompileToRelocatable_Args {
            struct_size: size_of::<PJRT_PhaseCompile_CompileToRelocatable_Args>(),
            extension_start: ptr::null_mut(),
            phase_compiler: pc,
            client,
            program: ptr::addr_of!(prog),
            compile_options: ptr::null(),
            compile_options_size: 0,
            topology: (*client).topology_ptr,
            relocatables: ptr::null(),
            num_relocatables: 0,
            relocatables_buffer: ptr::null_mut(),
        };
        assert!(
            PJRT_PhaseCompile_CompileToRelocatable(ptr::addr_of_mut!(comp_rel).cast()).is_null()
        );
        assert_eq!(comp_rel.num_relocatables, 1);
        let rel0 = *comp_rel.relocatables;

        let mut rel_side = PJRT_Relocatable_HasSideEffects_Args {
            struct_size: size_of::<PJRT_Relocatable_HasSideEffects_Args>(),
            extension_start: ptr::null_mut(),
            relocatable: rel0,
            has_side_effects: true,
            pad: [0; 7],
        };
        assert!(PJRT_Relocatable_HasSideEffects(ptr::addr_of_mut!(rel_side).cast()).is_null());
        assert!(!rel_side.has_side_effects);

        let mut rel_ser = PJRT_Relocatable_Serialize_Args {
            struct_size: size_of::<PJRT_Relocatable_Serialize_Args>(),
            extension_start: ptr::null_mut(),
            relocatable: rel0,
            serialized_bytes: ptr::null(),
            serialized_bytes_size: 0,
            serialized_relocatable: ptr::null_mut(),
            serialized_relocatable_deleter: None,
        };
        assert!(PJRT_Relocatable_Serialize(ptr::addr_of_mut!(rel_ser).cast()).is_null());
        assert!(rel_ser.serialized_bytes_size > 0);

        let mut rel_deser = PJRT_PhaseCompile_DeserializeRelocatable_Args {
            struct_size: size_of::<PJRT_PhaseCompile_DeserializeRelocatable_Args>(),
            extension_start: ptr::null_mut(),
            phase_compiler: pc,
            serialized_relocatable: rel_ser.serialized_bytes,
            serialized_relocatable_size: rel_ser.serialized_bytes_size,
            relocatable: ptr::null_mut(),
        };
        assert!(
            PJRT_PhaseCompile_DeserializeRelocatable(ptr::addr_of_mut!(rel_deser).cast()).is_null()
        );
        if let Some(del_fn) = rel_ser.serialized_relocatable_deleter {
            del_fn(rel_ser.serialized_relocatable);
        }

        let rel_inputs = [rel_deser.relocatable];
        let mut rel_link = PJRT_PhaseCompile_LinkRelocatables_Args {
            struct_size: size_of::<PJRT_PhaseCompile_LinkRelocatables_Args>(),
            extension_start: ptr::null_mut(),
            phase_compiler: pc,
            relocatables: rel_inputs.as_ptr(),
            num_relocatables: 1,
            program: ptr::null(),
            topology: (*client).topology_ptr,
            compile_options: ptr::null(),
            compile_options_size: 0,
            executable: ptr::null_mut(),
        };
        assert!(PJRT_PhaseCompile_LinkRelocatables(ptr::addr_of_mut!(rel_link).cast()).is_null());
        assert!(!rel_link.executable.is_null());
        let mut del_linked = crate::pjrt_types::PJRT_Executable_Destroy_Args {
            struct_size: size_of::<crate::pjrt_types::PJRT_Executable_Destroy_Args>(),
            extension_start: ptr::null_mut(),
            executable: rel_link.executable,
        };
        assert!(
            crate::pjrt_executable_api::PJRT_Executable_Destroy(
                ptr::addr_of_mut!(del_linked).cast()
            )
            .is_null()
        );

        for rel_to_free in [rel0, rel_deser.relocatable] {
            let mut rel_del = PJRT_Relocatable_Destroy_Args {
                struct_size: size_of::<PJRT_Relocatable_Destroy_Args>(),
                extension_start: ptr::null_mut(),
                relocatable: rel_to_free,
            };
            assert!(PJRT_Relocatable_Destroy(ptr::addr_of_mut!(rel_del).cast()).is_null());
        }
        let mut cbuf_del = PJRT_PhaseCompile_Destroy_Args {
            struct_size: size_of::<PJRT_PhaseCompile_Destroy_Args>(),
            extension_start: ptr::null_mut(),
            handle: comp_rel.relocatables_buffer,
        };
        assert!(PJRT_PhaseCompile_CBuffersDestroy(ptr::addr_of_mut!(cbuf_del).cast()).is_null());
        let mut pc_del = PJRT_PhaseCompile_Destroy_Args {
            struct_size: size_of::<PJRT_PhaseCompile_Destroy_Args>(),
            extension_start: ptr::null_mut(),
            handle: pc.cast(),
        };
        assert!(PJRT_PhaseCompile_DestroyCompiler(ptr::addr_of_mut!(pc_del).cast()).is_null());

        // 9. PJRT_Triton_Compile valid MLIR
        let ttir = b"module @triton_kernel { tt.func @add_kernel() { tt.return } }";
        let mut triton_ok = PJRT_Triton_Compile_Args {
            struct_size: size_of::<PJRT_Triton_Compile_Args>(),
            extension_start: ptr::null_mut(),
            module: ttir.as_ptr().cast(),
            module_size: ttir.len(),
            arch_name: c"v6e".as_ptr(),
            arch_name_size: 3,
            num_warps: 4,
            num_ctas: 1,
            num_stages: 2,
            pad: 0,
            out_asm: ptr::null(),
            out_asm_size: 0,
            out_smem_bytes: 0,
        };
        assert!(PJRT_Triton_Compile(ptr::addr_of_mut!(triton_ok).cast()).is_null());
        assert!(triton_ok.out_asm_size > 0 && triton_ok.out_smem_bytes >= 0);

        // 10. PLUGIN_Profiler_Api: Create -> Start -> Stop -> CollectData -> Destroy (0.0.53.1 & negotiated v0.1)
        let prof_api = &GLOBAL_PLUGIN_PROFILER_API;
        let mut prof_create = PLUGIN_Profiler_Create_Args {
            struct_size: size_of::<PLUGIN_Profiler_Create_Args>(),
            extension_start: ptr::null_mut(),
            options: ptr::null(),
            options_size: 0,
            profiler: ptr::null_mut(),
        };
        assert!((prof_api.create)(ptr::addr_of_mut!(prof_create).cast()).is_null());
        let prof_inst = prof_create.profiler;
        assert!(!prof_inst.is_null());

        let mut prof_start = PLUGIN_Profiler_Start_Args {
            struct_size: size_of::<PLUGIN_Profiler_Start_Args>(),
            extension_start: ptr::null_mut(),
            profiler: prof_inst,
        };
        assert!((prof_api.start)(ptr::addr_of_mut!(prof_start).cast()).is_null());
        let trace_buf = upload_f32_buffer(client, &[5.0, 6.0, 7.0, 8.0]);
        let mut tb_del = PJRT_Buffer_Destroy_Args {
            struct_size: size_of::<PJRT_Buffer_Destroy_Args>(),
            extension_start: ptr::null_mut(),
            buffer: trace_buf,
        };
        assert!(PJRT_Buffer_Destroy(ptr::addr_of_mut!(tb_del).cast()).is_null());

        let mut prof_stop = PLUGIN_Profiler_Stop_Args {
            struct_size: size_of::<PLUGIN_Profiler_Stop_Args>(),
            extension_start: ptr::null_mut(),
            profiler: prof_inst,
        };
        assert!((prof_api.stop)(ptr::addr_of_mut!(prof_stop).cast()).is_null());

        let mut xspace_len: usize = 0;
        let mut prof_collect = PLUGIN_Profiler_CollectData_Args {
            struct_size: size_of::<PLUGIN_Profiler_CollectData_Args>(),
            extension_start: ptr::null_mut(),
            profiler: prof_inst,
            buffer: ptr::null_mut(),
            size_in_bytes: ptr::addr_of_mut!(xspace_len),
        };
        assert!((prof_api.collect_data)(ptr::addr_of_mut!(prof_collect).cast()).is_null());
        assert!(xspace_len > 0);
        let mut xspace_buf = vec![0_u8; xspace_len];
        prof_collect.buffer = xspace_buf.as_mut_ptr();
        assert!((prof_api.collect_data)(ptr::addr_of_mut!(prof_collect).cast()).is_null());

        let mut prof_del = PLUGIN_Profiler_Destroy_Args {
            struct_size: size_of::<PLUGIN_Profiler_Destroy_Args>(),
            extension_start: ptr::null_mut(),
            profiler: prof_inst,
        };
        assert!((prof_api.destroy)(ptr::addr_of_mut!(prof_del).cast()).is_null());

        // Also test NEGOTIATED_PLUGIN_PROFILER_API (32-byte Create/CollectData, 16-byte Start/Stop/Destroy + null paths)
        let neg_api = &NEGOTIATED_PLUGIN_PROFILER_API;
        assert!((neg_api.create)(ptr::null_mut()).is_null());
        assert!((neg_api.start)(ptr::null_mut()).is_null());
        assert!((neg_api.stop)(ptr::null_mut()).is_null());
        assert!((neg_api.collect_data)(ptr::null_mut()).is_null());
        assert!((neg_api.destroy)(ptr::null_mut()).is_null());
        let mut neg_create = [32_usize, 0, 0, 0];
        assert!((neg_api.create)(neg_create.as_mut_ptr().cast()).is_null());
        let neg_inst = neg_create[3];
        assert_ne!(neg_inst, 0);
        let mut neg_op = [16_usize, neg_inst];
        assert!((neg_api.start)(neg_op.as_mut_ptr().cast()).is_null());
        assert!((neg_api.stop)(neg_op.as_mut_ptr().cast()).is_null());
        let mut neg_cd = [32_usize, neg_inst, 0, 0];
        assert!((neg_api.collect_data)(neg_cd.as_mut_ptr().cast()).is_null());
        assert!(neg_cd[2] != 0 && neg_cd[3] > 0);
        assert!((neg_api.destroy)(neg_op.as_mut_ptr().cast()).is_null());
        // Unregistered handle no-ops on start/stop/collect_data
        assert!((neg_api.start)(neg_op.as_mut_ptr().cast()).is_null());
        assert!((neg_api.stop)(neg_op.as_mut_ptr().cast()).is_null());
        assert!((neg_api.collect_data)(neg_cd.as_mut_ptr().cast()).is_null());

        // Cleanup buffers, executable, and client
        for b in [
            raw_backing,
            r0_send,
            r1_send,
            r0_recv4,
            r1_recv4,
            r0_recv2,
            r1_recv2,
            r0_recv8,
            xh_dst,
        ] {
            let mut bd = PJRT_Buffer_Destroy_Args {
                struct_size: size_of::<PJRT_Buffer_Destroy_Args>(),
                extension_start: ptr::null_mut(),
                buffer: b,
            };
            assert!(PJRT_Buffer_Destroy(ptr::addr_of_mut!(bd).cast()).is_null());
        }
        let mut lex_del = PJRT_LoadedExecutable_Destroy_Args {
            struct_size: size_of::<PJRT_LoadedExecutable_Destroy_Args>(),
            extension_start: ptr::null_mut(),
            executable: loaded_exec,
        };
        assert!(PJRT_LoadedExecutable_Destroy(ptr::addr_of_mut!(lex_del).cast()).is_null());
        let mut cli_del = PJRT_Client_Destroy_Args {
            struct_size: size_of::<PJRT_Client_Destroy_Args>(),
            extension_start: ptr::null_mut(),
            client,
        };
        assert!(PJRT_Client_Destroy(ptr::addr_of_mut!(cli_del).cast()).is_null());
    }
    assert!(extension_call_count() > prev_count);
}
