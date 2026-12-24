//! Exhaustive compiler, executable, memory, collectives, and profiler extension tests.

#![allow(
    clippy::cognitive_complexity,
    clippy::too_many_lines,
    clippy::similar_names,
    clippy::items_after_statements,
    clippy::float_cmp
)]

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

/// Exercises all remaining functions and branches across `extensions.rs`, `compiler.rs`,
/// `executable.rs`, `memory.rs`, `collectives.rs`, and `profiler.rs`.
#[test]
fn test_compiler_executable_memory_collectives_profiler_exhaustive() {
    use libtpu_core::proto::ProtoSchemaMessage as _;

    // SAFETY: Exercising all remaining PJRT extension C ABI entrypoints with valid stack structs.
    unsafe {
        // 1. `extensions.rs` helpers (`PJRT_Extension_ValidateArgs`, `free_phase_compile_buffer`, negotiated profiler)
        assert_and_free_pjrt_error(PJRT_Extension_ValidateArgs(ptr::null_mut()), 3);
        let mut bad_val_sz = 4_usize;
        assert_and_free_pjrt_error(
            PJRT_Extension_ValidateArgs(ptr::addr_of_mut!(bad_val_sz).cast()),
            3,
        );
        let mut ok_val = [16_usize, 0_usize];
        assert!(PJRT_Extension_ValidateArgs(ok_val.as_mut_ptr().cast()).is_null());
        free_phase_compile_buffer(ptr::null_mut());

        // Client + Executable setup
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

        let mlir_code = b"module @ext_add { func.func @main(%arg0: tensor<4xf32>, %arg1: tensor<4xf32>) -> tensor<4xf32> { %0 = stablehlo.add %arg0, %arg1 : tensor<4xf32> return %0 : tensor<4xf32> } }";
        let prog = PJRT_Program {
            struct_size: size_of::<PJRT_Program>(),
            extension_start: ptr::null_mut(),
            code: mlir_code.as_ptr().cast_mut().cast(),
            code_size: mlir_code.len(),
            format: c"mlir".as_ptr(),
            format_size: 4,
        };
        let mut c_args = crate::pjrt_types::PJRT_Client_Compile_Args {
            struct_size: size_of::<crate::pjrt_types::PJRT_Client_Compile_Args>(),
            extension_start: ptr::null_mut(),
            client,
            program: ptr::addr_of!(prog),
            compile_options: ptr::null(),
            compile_options_size: 0,
            executable: ptr::null_mut(),
        };
        assert!(crate::PJRT_Client_Compile(ptr::addr_of_mut!(c_args).cast()).is_null());
        let loaded_exec = c_args.executable;
        let mut get_ex = crate::pjrt_types::PJRT_LoadedExecutable_GetExecutable_Args {
            struct_size: size_of::<crate::pjrt_types::PJRT_LoadedExecutable_GetExecutable_Args>(),
            extension_start: ptr::null_mut(),
            loaded_executable: loaded_exec,
            executable: ptr::null_mut(),
        };
        assert!(
            crate::pjrt_executable_api::PJRT_LoadedExecutable_GetExecutable(
                ptr::addr_of_mut!(get_ex).cast()
            )
            .is_null()
        );
        let exec_ptr = get_ex.executable;

        // 2. Compiler / PhaseCompile / Relocatable / Triton / FFI / Callback / XlaTransform
        assert_and_free_pjrt_error(PJRT_XlaTransform_List(ptr::null_mut()), 3);
        let mut bad_list = PJRT_XlaTransform_List_Args {
            struct_size: 8,
            extension_start: ptr::null_mut(),
            names_out: ptr::null(),
            num_names_out: 0,
            name_sizes_out: ptr::null(),
        };
        assert_and_free_pjrt_error(
            PJRT_XlaTransform_List(ptr::addr_of_mut!(bad_list).cast()),
            3,
        );
        let mut wait_all = PJRT_XlaTransform_WaitForAll_Args {
            struct_size: size_of::<PJRT_XlaTransform_WaitForAll_Args>(),
            extension_start: ptr::null_mut(),
            client,
        };
        assert!(PJRT_XlaTransform_WaitForAll(ptr::addr_of_mut!(wait_all).cast()).is_null());

        let bad_utf8 = [0xff_u8, 0xfe];
        let mut reg_bad_utf8 = PJRT_XlaTransform_Register_Args {
            struct_size: size_of::<PJRT_XlaTransform_Register_Args>(),
            extension_start: ptr::null_mut(),
            name: bad_utf8.as_ptr().cast(),
            name_size: 2,
            transform_fn: 1,
        };
        assert_and_free_pjrt_error(
            PJRT_XlaTransform_Register(ptr::addr_of_mut!(reg_bad_utf8).cast()),
            3,
        );
        for i in 0..66_usize {
            let mut l32 = PJRT_XlaTransform_List_Args {
                struct_size: if i % 2 == 0 { 32 } else { 40 },
                extension_start: ptr::null_mut(),
                names_out: ptr::null(),
                num_names_out: 0,
                name_sizes_out: ptr::null(),
            };
            assert!(PJRT_XlaTransform_List(ptr::addr_of_mut!(l32).cast()).is_null());
        }

        // Callback register (`Some` & `None`) + invoke (`Some` & `None` & null client)
        let mut cb_hits = 0_usize;
        let mut cb_reg = PJRT_Callback_Register_Args {
            struct_size: size_of::<PJRT_Callback_Register_Args>(),
            extension_start: ptr::null_mut(),
            client,
            callback_type: 7,
            callback_fn: Some(dummy_runtime_cb),
            user_arg: ptr::addr_of_mut!(cb_hits).cast(),
        };
        assert!(PJRT_Callback_RegisterCallback(ptr::addr_of_mut!(cb_reg).cast()).is_null());
        let mut cb_inv = PJRT_Callback_Invoke_Args {
            struct_size: size_of::<PJRT_Callback_Invoke_Args>(),
            extension_start: ptr::null_mut(),
            client,
            callback_type: 7,
            payload: ptr::null_mut(),
        };
        assert!(PJRT_Callback_InvokeCallback(ptr::addr_of_mut!(cb_inv).cast()).is_null());
        assert_eq!(cb_hits, 1);
        cb_reg.callback_fn = None;
        assert!(PJRT_Callback_RegisterCallback(ptr::addr_of_mut!(cb_reg).cast()).is_null());
        assert!(PJRT_Callback_InvokeCallback(ptr::addr_of_mut!(cb_inv).cast()).is_null());
        assert_eq!(cb_hits, 1);
        cb_reg.client = ptr::null_mut();
        assert!(PJRT_Callback_RegisterCallback(ptr::addr_of_mut!(cb_reg).cast()).is_null());
        cb_inv.client = ptr::null_mut();
        assert!(PJRT_Callback_InvokeCallback(ptr::addr_of_mut!(cb_inv).cast()).is_null());

        // PhaseCompile GetCompiler / GetPhaseNames / RunPhase / CBuffersDestroy / DestroyCompiler
        let mut get_pc = PJRT_PhaseCompile_GetCompiler_Args {
            struct_size: size_of::<PJRT_PhaseCompile_GetCompiler_Args>(),
            extension_start: ptr::null_mut(),
            client,
            compiler_out: ptr::null_mut(),
        };
        assert!(PJRT_PhaseCompile_GetCompiler(ptr::addr_of_mut!(get_pc).cast()).is_null());
        let pc_handle = get_pc.compiler_out;

        let mut pnames = PJRT_PhaseCompile_GetPhaseNames_Args {
            struct_size: size_of::<PJRT_PhaseCompile_GetPhaseNames_Args>(),
            extension_start: ptr::null_mut(),
            phase_compiler: pc_handle.cast_const(),
            phase_names: ptr::null(),
            phase_names_sizes: ptr::null(),
            num_phase_names: 0,
        };
        assert!(PJRT_PhaseCompile_GetPhaseNames(ptr::addr_of_mut!(pnames).cast()).is_null());
        assert_eq!(pnames.num_phase_names, 5);

        let hlo_in = b"HloModule p\nENTRY main {\n  p0 = f32[4] parameter(0)\n  ROOT r = f32[4] add(p0, p0)\n}\n";
        let mut run_p = PJRT_PhaseCompile_RunPhase_Args {
            struct_size: size_of::<PJRT_PhaseCompile_RunPhase_Args>(),
            extension_start: ptr::null_mut(),
            phase_compiler: pc_handle,
            input_bytes: hlo_in.as_ptr().cast(),
            input_size: hlo_in.len(),
            phase_name: c"stablehlo_to_hlo".as_ptr(),
            output_status: 0,
        };
        assert!(PJRT_PhaseCompile_RunPhase(ptr::addr_of_mut!(run_p).cast()).is_null());
        assert!(run_p.output_status > 0);
        run_p.phase_compiler = ptr::null_mut();
        run_p.input_bytes = ptr::null();
        run_p.input_size = 0;
        run_p.phase_name = ptr::null();
        assert!(PJRT_PhaseCompile_RunPhase(ptr::addr_of_mut!(run_p).cast()).is_null());

        // Relocatable remaining queries & error branches
        let rel_prog = PJRT_Program {
            struct_size: size_of::<PJRT_Program>(),
            extension_start: ptr::null_mut(),
            code: hlo_in.as_ptr().cast_mut().cast(),
            code_size: hlo_in.len(),
            format: c"hlo".as_ptr(),
            format_size: 3,
        };
        let mut comp_rel = PJRT_PhaseCompile_CompileToRelocatable_Args {
            struct_size: size_of::<PJRT_PhaseCompile_CompileToRelocatable_Args>(),
            extension_start: ptr::null_mut(),
            phase_compiler: pc_handle.cast_const(),
            client,
            program: ptr::addr_of!(rel_prog),
            compile_options: ptr::null(),
            compile_options_size: 0,
            topology: ptr::null(),
            relocatables: ptr::null(),
            num_relocatables: 0,
            relocatables_buffer: ptr::null_mut(),
        };
        assert!(
            PJRT_PhaseCompile_CompileToRelocatable(ptr::addr_of_mut!(comp_rel).cast()).is_null()
        );
        assert_eq!(comp_rel.num_relocatables, 1);
        let rel = *comp_rel.relocatables;

        let mut comp_rel_null_prog = PJRT_PhaseCompile_CompileToRelocatable_Args {
            program: ptr::null(),
            ..comp_rel
        };
        assert_and_free_pjrt_error(
            PJRT_PhaseCompile_CompileToRelocatable(ptr::addr_of_mut!(comp_rel_null_prog).cast()),
            3,
        );

        let mut str_q = PJRT_Relocatable_StringQuery_Args {
            struct_size: size_of::<PJRT_Relocatable_StringQuery_Args>(),
            extension_start: ptr::null_mut(),
            relocatable: rel.cast_const(),
            value_ptr: ptr::null(),
            value_size: 0,
        };
        assert!(PJRT_Relocatable_BuildId(ptr::addr_of_mut!(str_q).cast()).is_null());
        assert!(PJRT_Relocatable_CallBackendConfig(ptr::addr_of_mut!(str_q).cast()).is_null());
        str_q.relocatable = ptr::null();
        assert_and_free_pjrt_error(PJRT_Relocatable_Name(ptr::addr_of_mut!(str_q).cast()), 3);
        assert_and_free_pjrt_error(PJRT_Relocatable_BuildId(ptr::addr_of_mut!(str_q).cast()), 3);
        assert_and_free_pjrt_error(
            PJRT_Relocatable_CallBackendConfig(ptr::addr_of_mut!(str_q).cast()),
            3,
        );

        let mut side_fx = PJRT_Relocatable_HasSideEffects_Args {
            struct_size: size_of::<PJRT_Relocatable_HasSideEffects_Args>(),
            extension_start: ptr::null_mut(),
            relocatable: rel.cast_const(),
            has_side_effects: true,
            pad: [0; 7],
        };
        assert!(PJRT_Relocatable_HasSideEffects(ptr::addr_of_mut!(side_fx).cast()).is_null());
        assert!(!side_fx.has_side_effects);
        side_fx.relocatable = ptr::null();
        assert_and_free_pjrt_error(
            PJRT_Relocatable_HasSideEffects(ptr::addr_of_mut!(side_fx).cast()),
            3,
        );
        assert_and_free_pjrt_error(PJRT_Relocatable_HasSideEffects(ptr::null_mut()), 3);
        let mut undersized_sfx = PJRT_Relocatable_HasSideEffects_Args {
            struct_size: 8,
            ..side_fx
        };
        assert_and_free_pjrt_error(
            PJRT_Relocatable_HasSideEffects(ptr::addr_of_mut!(undersized_sfx).cast()),
            3,
        );

        let mut et = PJRT_Relocatable_ElementTypes_Args {
            struct_size: size_of::<PJRT_Relocatable_ElementTypes_Args>(),
            extension_start: ptr::null_mut(),
            relocatable: rel.cast_const(),
            element_types: ptr::null(),
            num_types: 0,
        };
        assert!(PJRT_Relocatable_ParameterElementTypes(ptr::addr_of_mut!(et).cast()).is_null());
        assert!(PJRT_Relocatable_OutputElementTypes(ptr::addr_of_mut!(et).cast()).is_null());
        et.relocatable = ptr::null();
        assert_and_free_pjrt_error(
            PJRT_Relocatable_ParameterElementTypes(ptr::addr_of_mut!(et).cast()),
            3,
        );
        assert_and_free_pjrt_error(
            PJRT_Relocatable_OutputElementTypes(ptr::addr_of_mut!(et).cast()),
            3,
        );

        let mut dims_q = PJRT_Relocatable_Dimensions_Args {
            struct_size: size_of::<PJRT_Relocatable_Dimensions_Args>(),
            extension_start: ptr::null_mut(),
            relocatable: rel.cast_const(),
            num_items: 0,
            dims: ptr::null(),
            dim_sizes: ptr::null(),
        };
        assert!(PJRT_Relocatable_ParameterDimensions(ptr::addr_of_mut!(dims_q).cast()).is_null());
        assert!(PJRT_Relocatable_OutputDimensions(ptr::addr_of_mut!(dims_q).cast()).is_null());
        dims_q.relocatable = ptr::null();
        assert_and_free_pjrt_error(
            PJRT_Relocatable_ParameterDimensions(ptr::addr_of_mut!(dims_q).cast()),
            3,
        );
        assert_and_free_pjrt_error(
            PJRT_Relocatable_OutputDimensions(ptr::addr_of_mut!(dims_q).cast()),
            3,
        );

        let mut lay_q = PJRT_Relocatable_Layouts_Args {
            struct_size: size_of::<PJRT_Relocatable_Layouts_Args>(),
            extension_start: ptr::null_mut(),
            relocatable: rel.cast_const(),
            num_layouts: 0,
            layouts: ptr::null(),
        };
        assert!(PJRT_Relocatable_ParameterLayouts(ptr::addr_of_mut!(lay_q).cast()).is_null());
        assert!(PJRT_Relocatable_OutputLayouts(ptr::addr_of_mut!(lay_q).cast()).is_null());
        lay_q.relocatable = ptr::null();
        assert_and_free_pjrt_error(
            PJRT_Relocatable_ParameterLayouts(ptr::addr_of_mut!(lay_q).cast()),
            3,
        );
        assert_and_free_pjrt_error(
            PJRT_Relocatable_OutputLayouts(ptr::addr_of_mut!(lay_q).cast()),
            3,
        );

        let mut alias_q = PJRT_Relocatable_ParameterOutputAliases_Args {
            struct_size: size_of::<PJRT_Relocatable_ParameterOutputAliases_Args>(),
            extension_start: ptr::null_mut(),
            relocatable: rel.cast_const(),
            num_parameters: 99,
            parameter_output_aliases: ptr::null(),
        };
        assert!(
            PJRT_Relocatable_ParameterOutputAliases(ptr::addr_of_mut!(alias_q).cast()).is_null()
        );
        alias_q.relocatable = ptr::null();
        assert_and_free_pjrt_error(
            PJRT_Relocatable_ParameterOutputAliases(ptr::addr_of_mut!(alias_q).cast()),
            3,
        );

        let mut rel_ser_bad = PJRT_Relocatable_Serialize_Args {
            struct_size: size_of::<PJRT_Relocatable_Serialize_Args>(),
            extension_start: ptr::null_mut(),
            relocatable: ptr::null(),
            serialized_bytes: ptr::null(),
            serialized_bytes_size: 0,
            serialized_relocatable: ptr::null_mut(),
            serialized_relocatable_deleter: None,
        };
        assert_and_free_pjrt_error(
            PJRT_Relocatable_Serialize(ptr::addr_of_mut!(rel_ser_bad).cast()),
            3,
        );

        let mut deser_bad = PJRT_PhaseCompile_DeserializeRelocatable_Args {
            struct_size: size_of::<PJRT_PhaseCompile_DeserializeRelocatable_Args>(),
            extension_start: ptr::null_mut(),
            phase_compiler: pc_handle.cast_const(),
            serialized_relocatable: ptr::null(),
            serialized_relocatable_size: 0,
            relocatable: ptr::null_mut(),
        };
        assert_and_free_pjrt_error(
            PJRT_PhaseCompile_DeserializeRelocatable(ptr::addr_of_mut!(deser_bad).cast()),
            3,
        );

        let mut link_bad = PJRT_PhaseCompile_LinkRelocatables_Args {
            struct_size: size_of::<PJRT_PhaseCompile_LinkRelocatables_Args>(),
            extension_start: ptr::null_mut(),
            phase_compiler: pc_handle.cast_const(),
            relocatables: ptr::null(),
            num_relocatables: 0,
            program: ptr::null(),
            compile_options: ptr::null(),
            compile_options_size: 0,
            topology: ptr::null(),
            executable: ptr::null_mut(),
        };
        assert_and_free_pjrt_error(
            PJRT_PhaseCompile_LinkRelocatables(ptr::addr_of_mut!(link_bad).cast()),
            3,
        );
        let null_rel_arr: [*mut crate::pjrt_types::PJRT_Relocatable; 1] = [ptr::null_mut()];
        link_bad.relocatables = null_rel_arr.as_ptr();
        link_bad.num_relocatables = 1;
        assert_and_free_pjrt_error(
            PJRT_PhaseCompile_LinkRelocatables(ptr::addr_of_mut!(link_bad).cast()),
            3,
        );
        let mixed_rel_arr = [rel, ptr::null_mut()];
        link_bad.relocatables = mixed_rel_arr.as_ptr();
        link_bad.num_relocatables = 2;
        assert_and_free_pjrt_error(
            PJRT_PhaseCompile_LinkRelocatables(ptr::addr_of_mut!(link_bad).cast()),
            3,
        );

        let mut cbuf_del = PJRT_PhaseCompile_Destroy_Args {
            struct_size: size_of::<PJRT_PhaseCompile_Destroy_Args>(),
            extension_start: ptr::null_mut(),
            handle: comp_rel.relocatables_buffer,
        };
        assert!(PJRT_PhaseCompile_CBuffersDestroy(ptr::addr_of_mut!(cbuf_del).cast()).is_null());

        let mut rel_del = PJRT_Relocatable_Destroy_Args {
            struct_size: size_of::<PJRT_Relocatable_Destroy_Args>(),
            extension_start: ptr::null_mut(),
            relocatable: rel,
        };
        assert!(PJRT_Relocatable_Destroy(ptr::addr_of_mut!(rel_del).cast()).is_null());
        assert!(PJRT_Relocatable_Destroy(ptr::addr_of_mut!(rel_del).cast()).is_null());

        let mut pc_del = PJRT_PhaseCompile_Destroy_Args {
            struct_size: size_of::<PJRT_PhaseCompile_Destroy_Args>(),
            extension_start: ptr::null_mut(),
            handle: pc_handle.cast(),
        };
        assert!(PJRT_PhaseCompile_DestroyCompiler(ptr::addr_of_mut!(pc_del).cast()).is_null());
        pc_del.handle = ptr::null_mut();
        assert!(PJRT_PhaseCompile_DestroyCompiler(ptr::addr_of_mut!(pc_del).cast()).is_null());

        // Triton invalid UTF-8 & unbalanced braces & FreeAsm(null, 0)
        let mut tr_bad_utf8 = PJRT_Triton_Compile_Args {
            struct_size: size_of::<PJRT_Triton_Compile_Args>(),
            extension_start: ptr::null_mut(),
            module: bad_utf8.as_ptr().cast(),
            module_size: 2,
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
            PJRT_Triton_Compile(ptr::addr_of_mut!(tr_bad_utf8).cast()),
            13,
        );
        let unbal = b"module { func.func @main() {";
        tr_bad_utf8.module = unbal.as_ptr().cast();
        tr_bad_utf8.module_size = unbal.len();
        assert_and_free_pjrt_error(
            PJRT_Triton_Compile(ptr::addr_of_mut!(tr_bad_utf8).cast()),
            13,
        );
        PJRT_Triton_FreeAsm(ptr::null(), 0);

        // OpenXLA FFI 3-slot error & 40/48/52/64-byte branches
        assert_and_free_pjrt_error(PJRT_FFI_TypeID_Register(ptr::null_mut()), 3);
        assert_and_free_pjrt_error(PJRT_FFI_UserData_Add(ptr::null_mut()), 3);
        assert_and_free_pjrt_error(PJRT_FFI_Register_Handler(ptr::null_mut()), 3);

        let mut ffi_tid_bad = PJRT_FFI_TypeID_Register_Args {
            struct_size: 8,
            extension_start: ptr::null_mut(),
            type_name: c"my_type".as_ptr(),
            type_name_size: 7,
            type_id: 0,
            type_info: ptr::null(),
        };
        assert_and_free_pjrt_error(
            PJRT_FFI_TypeID_Register(ptr::addr_of_mut!(ffi_tid_bad).cast()),
            3,
        );

        let del_counter = std::sync::atomic::AtomicUsize::new(0);
        let mut ffi_ud = PJRT_FFI_UserData_Add_Args {
            struct_size: 8,
            extension_start: ptr::null_mut(),
            context: ptr::null_mut(),
            type_id: 1,
            data: ptr::addr_of!(del_counter).cast_mut().cast(),
            deleter: Some(dummy_ffi_user_data_deleter),
        };
        assert_and_free_pjrt_error(PJRT_FFI_UserData_Add(ptr::addr_of_mut!(ffi_ud).cast()), 3);
        ffi_ud.struct_size = 40;
        assert!(PJRT_FFI_UserData_Add(ptr::addr_of_mut!(ffi_ud).cast()).is_null());
        ffi_ud.struct_size = 48;
        assert!(PJRT_FFI_UserData_Add(ptr::addr_of_mut!(ffi_ud).cast()).is_null());
        assert_eq!(del_counter.load(std::sync::atomic::Ordering::Relaxed), 1);

        let mut ffi_rh = PJRT_FFI_Register_Handler_Args {
            struct_size: 8,
            extension_start: ptr::null_mut(),
            target_name: c"custom_op".as_ptr(),
            target_name_size: 9,
            handler: Some(dummy_typed_ffi_handler),
            platform_name: c"TPU".as_ptr(),
            platform_name_size: 3,
            traits: 0,
            pad: 0,
        };
        assert_and_free_pjrt_error(
            PJRT_FFI_Register_Handler(ptr::addr_of_mut!(ffi_rh).cast()),
            3,
        );
        ffi_rh.struct_size = 52;
        assert!(PJRT_FFI_Register_Handler(ptr::addr_of_mut!(ffi_rh).cast()).is_null());
        ffi_rh.struct_size = 64;
        assert!(PJRT_FFI_Register_Handler(ptr::addr_of_mut!(ffi_rh).cast()).is_null());

        // 3. AbiVersion, Shardings & TpuExecutable exhaustive branches
        let mut r_abi_null = PJRT_Client_RuntimeAbiVersion_Args {
            struct_size: size_of::<PJRT_Client_RuntimeAbiVersion_Args>(),
            extension_start: ptr::null_mut(),
            client: ptr::null(),
            abi_version: ptr::null_mut(),
        };
        assert!(PJRT_AbiVersion_ClientRuntime(ptr::addr_of_mut!(r_abi_null).cast()).is_null());
        let mut e_abi_null = PJRT_Executable_GetAbiVersion_Args {
            struct_size: size_of::<PJRT_Executable_GetAbiVersion_Args>(),
            extension_start: ptr::null_mut(),
            executable: ptr::null(),
            abi_version: ptr::null_mut(),
        };
        assert!(PJRT_AbiVersion_ExecutableGet(ptr::addr_of_mut!(e_abi_null).cast()).is_null());

        let mut compat_exec = PJRT_AbiVersion_IsCompatible_Args {
            struct_size: size_of::<PJRT_AbiVersion_IsCompatible_Args>(),
            extension_start: ptr::null_mut(),
            abi_version: r_abi_null.abi_version,
            other_abi_version: e_abi_null.abi_version,
            is_compatible_out: 0,
        };
        assert!(
            PJRT_AbiVersion_RuntimeCompatibleWithExecutable(ptr::addr_of_mut!(compat_exec).cast())
                .is_null()
        );
        assert_eq!(compat_exec.is_compatible_out, 1);
        compat_exec.other_abi_version = ptr::null();
        assert_and_free_pjrt_error(
            PJRT_AbiVersion_RuntimeCompatibleWithExecutable(ptr::addr_of_mut!(compat_exec).cast()),
            3,
        );
        assert_and_free_pjrt_error(
            PJRT_AbiVersion_RuntimeCompatibleWithRuntime(ptr::addr_of_mut!(compat_exec).cast()),
            3,
        );
        compat_exec.abi_version = ptr::null();
        assert_and_free_pjrt_error(
            PJRT_AbiVersion_RuntimeCompatibleWithExecutable(ptr::addr_of_mut!(compat_exec).cast()),
            3,
        );
        assert_and_free_pjrt_error(
            PJRT_AbiVersion_RuntimeCompatibleWithRuntime(ptr::addr_of_mut!(compat_exec).cast()),
            3,
        );

        if let Some(h) = crate::pjrt_helpers::borrow_live_handle_mut(r_abi_null.abi_version) {
            h.proto_bytes.clear();
        }
        if let Some(h) = crate::pjrt_helpers::borrow_live_handle_mut(e_abi_null.abi_version) {
            h.proto_bytes.clear();
        }
        for abi_p in [r_abi_null.abi_version.cast_const(), ptr::null()] {
            let mut rtp = PJRT_AbiVersion_ToProto_Args {
                struct_size: size_of::<PJRT_AbiVersion_ToProto_Args>(),
                extension_start: ptr::null_mut(),
                abi_version: abi_p,
                serialized_proto: ptr::null(),
                serialized_proto_size: 0,
                serialized_proto_holder: ptr::null_mut(),
            };
            assert!(PJRT_AbiVersion_RuntimeToProto(ptr::addr_of_mut!(rtp).cast()).is_null());
            pjrt_serialized_artifact_deleter(rtp.serialized_proto_holder);
            let mut rpid = PJRT_AbiVersion_PlatformId_Args {
                struct_size: size_of::<PJRT_AbiVersion_PlatformId_Args>(),
                extension_start: ptr::null_mut(),
                abi_version: abi_p,
                platform_id_out: 0,
            };
            assert!(PJRT_AbiVersion_RuntimePlatformId(ptr::addr_of_mut!(rpid).cast()).is_null());
        }
        for abi_p in [e_abi_null.abi_version.cast_const(), ptr::null()] {
            let mut etp = PJRT_AbiVersion_ToProto_Args {
                struct_size: size_of::<PJRT_AbiVersion_ToProto_Args>(),
                extension_start: ptr::null_mut(),
                abi_version: abi_p,
                serialized_proto: ptr::null(),
                serialized_proto_size: 0,
                serialized_proto_holder: ptr::null_mut(),
            };
            assert!(PJRT_AbiVersion_ExecutableToProto(ptr::addr_of_mut!(etp).cast()).is_null());
            let valid_exec_proto = std::slice::from_raw_parts(
                etp.serialized_proto.cast::<u8>(),
                etp.serialized_proto_size,
            )
            .to_vec();
            pjrt_serialized_artifact_deleter(etp.serialized_proto_holder);

            let mut epid = PJRT_AbiVersion_PlatformId_Args {
                struct_size: size_of::<PJRT_AbiVersion_PlatformId_Args>(),
                extension_start: ptr::null_mut(),
                abi_version: abi_p,
                platform_id_out: 0,
            };
            assert!(PJRT_AbiVersion_ExecutablePlatformId(ptr::addr_of_mut!(epid).cast()).is_null());

            if !abi_p.is_null() {
                let mut efp = PJRT_AbiVersion_FromProto_Args {
                    struct_size: size_of::<PJRT_AbiVersion_FromProto_Args>(),
                    extension_start: ptr::null_mut(),
                    serialized_proto: valid_exec_proto.as_ptr().cast(),
                    serialized_proto_size: valid_exec_proto.len(),
                    abi_version_out: ptr::null_mut(),
                };
                assert!(
                    PJRT_AbiVersion_ExecutableFromProto(ptr::addr_of_mut!(efp).cast()).is_null()
                );
                let mut edel = PJRT_AbiVersion_Destroy_Args {
                    struct_size: size_of::<PJRT_AbiVersion_Destroy_Args>(),
                    extension_start: ptr::null_mut(),
                    abi_version: efp.abi_version_out,
                };
                assert!(
                    PJRT_AbiVersion_ExecutableDestroy(ptr::addr_of_mut!(edel).cast()).is_null()
                );
            }
        }
        let non_utf8_abi = libtpu_core::proto::RuntimeAbiVersionProto {
            platform: TPU_PLATFORM_ID,
            version: vec![0xff, 0xfe],
        }
        .encode_proto();
        let mut rfp_non_utf8 = PJRT_AbiVersion_FromProto_Args {
            struct_size: size_of::<PJRT_AbiVersion_FromProto_Args>(),
            extension_start: ptr::null_mut(),
            serialized_proto: non_utf8_abi.as_ptr().cast(),
            serialized_proto_size: non_utf8_abi.len(),
            abi_version_out: ptr::null_mut(),
        };
        assert!(PJRT_AbiVersion_RuntimeFromProto(ptr::addr_of_mut!(rfp_non_utf8).cast()).is_null());
        let mut rdel = PJRT_AbiVersion_Destroy_Args {
            struct_size: size_of::<PJRT_AbiVersion_Destroy_Args>(),
            extension_start: ptr::null_mut(),
            abi_version: rfp_non_utf8.abi_version_out,
        };
        assert!(PJRT_AbiVersion_RuntimeDestroy(ptr::addr_of_mut!(rdel).cast()).is_null());
        rdel.abi_version = r_abi_null.abi_version;
        assert!(PJRT_AbiVersion_RuntimeDestroy(ptr::addr_of_mut!(rdel).cast()).is_null());
        rdel.abi_version = e_abi_null.abi_version;
        assert!(PJRT_AbiVersion_ExecutableDestroy(ptr::addr_of_mut!(rdel).cast()).is_null());
        assert_and_free_pjrt_error(
            PJRT_AbiVersion_ExecutableDestroy(ptr::addr_of_mut!(rdel).cast()),
            3,
        );

        let corrupt_wire = [0xff_u8; 11];
        let mut empty_fp = PJRT_AbiVersion_FromProto_Args {
            struct_size: size_of::<PJRT_AbiVersion_FromProto_Args>(),
            extension_start: ptr::null_mut(),
            serialized_proto: ptr::null(),
            serialized_proto_size: 0,
            abi_version_out: ptr::null_mut(),
        };
        assert!(PJRT_AbiVersion_RuntimeFromProto(ptr::addr_of_mut!(empty_fp).cast()).is_null());
        rdel.abi_version = empty_fp.abi_version_out;
        assert!(PJRT_AbiVersion_RuntimeDestroy(ptr::addr_of_mut!(rdel).cast()).is_null());

        let mut bad_fp = PJRT_AbiVersion_FromProto_Args {
            struct_size: size_of::<PJRT_AbiVersion_FromProto_Args>(),
            extension_start: ptr::null_mut(),
            serialized_proto: ptr::null(),
            serialized_proto_size: 4,
            abi_version_out: ptr::null_mut(),
        };
        assert_and_free_pjrt_error(
            PJRT_AbiVersion_RuntimeFromProto(ptr::addr_of_mut!(bad_fp).cast()),
            3,
        );
        assert_and_free_pjrt_error(
            PJRT_AbiVersion_ExecutableFromProto(ptr::addr_of_mut!(bad_fp).cast()),
            3,
        );
        bad_fp.serialized_proto = corrupt_wire.as_ptr().cast();
        bad_fp.serialized_proto_size = corrupt_wire.len();
        assert_and_free_pjrt_error(
            PJRT_AbiVersion_RuntimeFromProto(ptr::addr_of_mut!(bad_fp).cast()),
            3,
        );
        assert_and_free_pjrt_error(
            PJRT_AbiVersion_ExecutableFromProto(ptr::addr_of_mut!(bad_fp).cast()),
            3,
        );

        // Shardings (real & null executable) + TpuExecutable 9 slots
        for ex_opt in [exec_ptr.cast_const(), ptr::null()] {
            let mut sh_args = PJRT_Shardings_PJRT_Executable_Shardings_Args {
                struct_size: size_of::<PJRT_Shardings_PJRT_Executable_Shardings_Args>(),
                extension_start: ptr::null_mut(),
                executable: ex_opt.cast_mut(),
                num_items: 0,
                shardings: ptr::null(),
                sharding_sizes: ptr::null(),
            };
            assert!(PJRT_Shardings_ParameterShardings(ptr::addr_of_mut!(sh_args).cast()).is_null());
            assert!(PJRT_Shardings_OutputShardings(ptr::addr_of_mut!(sh_args).cast()).is_null());

            let mut pq = PJRT_TpuExecutable_ProtoQuery_Args {
                struct_size: size_of::<PJRT_TpuExecutable_ProtoQuery_Args>(),
                extension_start: ptr::null_mut(),
                executable: ex_opt,
                serialized_bytes: ptr::null(),
                serialized_bytes_size: 0,
                holder: ptr::null_mut(),
            };
            assert!(PJRT_TpuExecutable_GetTargetArguments(ptr::addr_of_mut!(pq).cast()).is_null());
            pjrt_serialized_artifact_deleter(pq.holder.cast());
            assert!(
                PJRT_TpuExecutable_GetHloModuleWithConfig(ptr::addr_of_mut!(pq).cast()).is_null()
            );
            pjrt_serialized_artifact_deleter(pq.holder.cast());
            assert!(
                PJRT_TpuExecutable_GetTpuCompilationEnvFieldAsString(ptr::addr_of_mut!(pq).cast())
                    .is_null()
            );
            pjrt_serialized_artifact_deleter(pq.holder.cast());

            let mut ms_q = PJRT_TpuExecutable_GetCompiledMemoryStats_Args {
                struct_size: size_of::<PJRT_TpuExecutable_GetCompiledMemoryStats_Args>(),
                extension_start: ptr::null_mut(),
                executable: ex_opt.cast_mut(),
                generated_code_size_in_bytes: 0,
                argument_size_in_bytes: 0,
                output_size_in_bytes: 0,
                alias_size_in_bytes: 0,
                temp_size_in_bytes: 0,
            };
            assert!(
                PJRT_TpuExecutable_GetCompiledMemoryStats(ptr::addr_of_mut!(ms_q).cast()).is_null()
            );

            let mut ca_q = PJRT_TpuExecutable_RunHloCostAnalysis_Args {
                struct_size: size_of::<PJRT_TpuExecutable_RunHloCostAnalysis_Args>(),
                extension_start: ptr::null_mut(),
                executable: ex_opt,
                num_properties_out: 0,
            };
            assert!(
                PJRT_TpuExecutable_RunHloCostAnalysis(ptr::addr_of_mut!(ca_q).cast()).is_null()
            );

            let mut fp_q = PJRT_TpuExecutable_GetFingerprint_Args {
                struct_size: size_of::<PJRT_TpuExecutable_GetFingerprint_Args>(),
                extension_start: ptr::null_mut(),
                executable: ex_opt,
                fingerprint_bytes: ptr::null(),
                fingerprint_size: 0,
                holder: ptr::null_mut(),
            };
            assert!(PJRT_TpuExecutable_GetFingerprint(ptr::addr_of_mut!(fp_q).cast()).is_null());
            pjrt_serialized_artifact_deleter(fp_q.holder.cast());
        }

        let sample_err = PJRT_Error_From_Code_Profiler_Helper();
        for err_opt in [sample_err.cast_const(), ptr::null()] {
            let mut err_chk = PJRT_TpuExecutable_ErrorCheck_Args {
                struct_size: size_of::<PJRT_TpuExecutable_ErrorCheck_Args>(),
                extension_start: ptr::null_mut(),
                error: err_opt,
                is_matched: 1,
            };
            assert!(
                PJRT_TpuExecutable_IsPredeterminedError(ptr::addr_of_mut!(err_chk).cast())
                    .is_null()
            );
            assert!(
                PJRT_TpuExecutable_IsCancellationPlaceholderError(
                    ptr::addr_of_mut!(err_chk).cast()
                )
                .is_null()
            );
        }
        let mut s_err_del = PJRT_Error_Destroy_Args {
            struct_size: size_of::<PJRT_Error_Destroy_Args>(),
            extension_start: ptr::null_mut(),
            error: sample_err,
        };
        PJRT_Error_Destroy(ptr::addr_of_mut!(s_err_del).cast());

        let valid_env_bytes = libtpu_core::proto::TpuCompilationEnvironmentProto {
            xla_tpu_enable_flash_attention: Some(true),
            ..libtpu_core::proto::TpuCompilationEnvironmentProto::default()
        }
        .encode_proto();
        for ex_m in [exec_ptr, ptr::null_mut()] {
            let mut set_env = PJRT_TpuExecutable_SetTpuCompilationEnv_Args {
                struct_size: size_of::<PJRT_TpuExecutable_SetTpuCompilationEnv_Args>(),
                extension_start: ptr::null_mut(),
                executable: ex_m,
                serialized_env: valid_env_bytes.as_ptr(),
                serialized_env_size: valid_env_bytes.len(),
            };
            assert!(
                PJRT_TpuExecutable_SetTpuCompilationEnv(ptr::addr_of_mut!(set_env).cast())
                    .is_null()
            );
            set_env.serialized_env = ptr::null();
            set_env.serialized_env_size = 0;
            assert!(
                PJRT_TpuExecutable_SetTpuCompilationEnv(ptr::addr_of_mut!(set_env).cast())
                    .is_null()
            );
        }
        let mut res_arg = PJRT_Megascale_Handle_Args {
            struct_size: size_of::<PJRT_Megascale_Handle_Args>(),
            extension_start: ptr::null_mut(),
            handle: ptr::null_mut(),
        };
        assert!(PJRT_TpuExecutable_Reserved(ptr::addr_of_mut!(res_arg).cast()).is_null());

        // 4. Memory / HostMemoryAllocator / ExecutableMetadata / Layouts / RawBuffer remaining branches
        let mut hma_get = PJRT_HostMemoryAllocator_Get_Args {
            struct_size: size_of::<PJRT_HostMemoryAllocator_Get_Args>(),
            extension_start: ptr::null_mut(),
            client,
            allocator_out: 0,
        };
        assert!(PJRT_HostMemoryAllocator_Get(ptr::addr_of_mut!(hma_get).cast()).is_null());
        let mut hma_alloc = PJRT_HostMemoryAllocator_Allocate_Args {
            struct_size: size_of::<PJRT_HostMemoryAllocator_Allocate_Args>(),
            extension_start: ptr::null_mut(),
            client,
            size: 128,
            numa_node: 0,
            pad: 0,
            ptr: ptr::null_mut(),
            deleter: None,
            deleter_arg: ptr::null_mut(),
        };
        assert!(PJRT_HostMemoryAllocator_Allocate(ptr::addr_of_mut!(hma_alloc).cast()).is_null());
        assert!(!hma_alloc.ptr.is_null());
        memory::pjrt_host_memory_deleter(hma_alloc.deleter_arg);
        memory::pjrt_host_memory_deleter(ptr::null_mut());

        for ex_m in [exec_ptr.cast_const(), ptr::null()] {
            let mut md_get = PJRT_Metadata_Get_Args {
                struct_size: size_of::<PJRT_Metadata_Get_Args>(),
                extension_start: ptr::null_mut(),
                executable: ex_m,
                metadata_out: ptr::null_mut(),
            };
            assert!(PJRT_ExecutableMetadata_Get(ptr::addr_of_mut!(md_get).cast()).is_null());
            let mut md_del = PJRT_Metadata_Destroy_Args {
                struct_size: size_of::<PJRT_Metadata_Destroy_Args>(),
                extension_start: ptr::null_mut(),
                metadata: md_get.metadata_out,
            };
            assert!(PJRT_ExecutableMetadata_Destroy(ptr::addr_of_mut!(md_del).cast()).is_null());
        }

        let mut mdesc_null = PJRT_DeviceDescription_MemoryDescriptions_Args {
            struct_size: size_of::<PJRT_DeviceDescription_MemoryDescriptions_Args>(),
            extension_start: ptr::null_mut(),
            device_description: ptr::null(),
            memory_descriptions: ptr::null(),
            num_memory_descriptions: 0,
            default_memory_index: 0,
        };
        assert!(PJRT_MemoryDescriptions_Get(ptr::addr_of_mut!(mdesc_null).cast()).is_null());
        let mut mdesc_kind = PJRT_MemoryDescription_Kind_Args {
            struct_size: size_of::<PJRT_MemoryDescription_Kind_Args>(),
            extension_start: ptr::null_mut(),
            memory_description: ptr::null(),
            kind: ptr::null(),
            kind_size: 0,
            kind_id: 0,
            pad: 0,
        };
        assert!(PJRT_MemoryDescription_Kind(ptr::addr_of_mut!(mdesc_kind).cast()).is_null());
        let mut md_list_del = PJRT_Metadata_Destroy_Args {
            struct_size: size_of::<PJRT_Metadata_Destroy_Args>(),
            extension_start: ptr::null_mut(),
            metadata: ptr::null_mut(),
        };
        assert!(PJRT_MemoryDescriptions_Destroy(ptr::addr_of_mut!(md_list_del).cast()).is_null());

        let test_buf = upload_f32_buffer(client, &[1.0, 2.0, 3.0, 4.0]);
        for b_opt in [test_buf, ptr::null_mut()] {
            let mut bml = PJRT_Layouts_PJRT_Buffer_MemoryLayout_Args {
                struct_size: size_of::<PJRT_Layouts_PJRT_Buffer_MemoryLayout_Args>(),
                extension_start: ptr::null_mut(),
                buffer: b_opt,
                layout: ptr::null_mut(),
            };
            assert!(PJRT_Layouts_Buffer_GetMemoryLayout(ptr::addr_of_mut!(bml).cast()).is_null());
            let mut ldel = PJRT_Layouts_MemoryLayout_Destroy_Args {
                struct_size: size_of::<PJRT_Layouts_MemoryLayout_Destroy_Args>(),
                extension_start: ptr::null_mut(),
                layout: bml.layout,
            };
            assert!(PJRT_Layouts_MemoryLayout_Destroy(ptr::addr_of_mut!(ldel).cast()).is_null());
        }
        let stride_layout =
            memory::alloc_registered_memory_layout(libtpu_core::types::MemoryLayout::Strides {
                byte_strides: vec![8, 4],
            });
        let mut lser = PJRT_Layouts_MemoryLayout_Serialize_Args {
            struct_size: size_of::<PJRT_Layouts_MemoryLayout_Serialize_Args>(),
            extension_start: ptr::null_mut(),
            layout: stride_layout,
            serialized_bytes: ptr::null(),
            serialized_bytes_size: 0,
            serialized_layout: ptr::null_mut(),
            serialized_layout_deleter: None,
        };
        assert!(PJRT_Layouts_MemoryLayout_Serialize(ptr::addr_of_mut!(lser).cast()).is_null());
        assert_eq!(
            std::slice::from_raw_parts(
                lser.serialized_bytes.cast::<u8>(),
                lser.serialized_bytes_size
            ),
            b"{1,0}"
        );
        pjrt_serialized_artifact_deleter(lser.serialized_layout);
        lser.layout = ptr::null();
        assert!(PJRT_Layouts_MemoryLayout_Serialize(ptr::addr_of_mut!(lser).cast()).is_null());
        assert!(
            std::slice::from_raw_parts(
                lser.serialized_bytes.cast::<u8>(),
                lser.serialized_bytes_size
            )
            .starts_with(b"{1,0:T(8,")
        );
        pjrt_serialized_artifact_deleter(lser.serialized_layout);
        let mut ldel_stride = PJRT_Layouts_MemoryLayout_Destroy_Args {
            struct_size: size_of::<PJRT_Layouts_MemoryLayout_Destroy_Args>(),
            extension_start: ptr::null_mut(),
            layout: stride_layout,
        };
        assert!(PJRT_Layouts_MemoryLayout_Destroy(ptr::addr_of_mut!(ldel_stride).cast()).is_null());
        ldel_stride.layout = ptr::null_mut();
        assert!(PJRT_Layouts_MemoryLayout_Destroy(ptr::addr_of_mut!(ldel_stride).cast()).is_null());

        let dims2 = [4_i64, 4];
        for (rank, expected_prefix) in [
            (0_usize, &b"{}"[..]),
            (1_usize, &b"{0:T("[..]),
            (2_usize, &b"{1,0:T(8,"[..]),
        ] {
            let mut def_lay = PJRT_Layouts_PJRT_Client_GetDefaultLayout_Args {
                struct_size: size_of::<PJRT_Layouts_PJRT_Client_GetDefaultLayout_Args>(),
                extension_start: ptr::null_mut(),
                client,
                elem_type: 11,
                pad: 0,
                dims: dims2.as_ptr(),
                num_dims: rank,
                layout: ptr::null_mut(),
            };
            assert!(
                PJRT_Layouts_Client_GetDefaultLayout(ptr::addr_of_mut!(def_lay).cast()).is_null()
            );
            lser.layout = def_lay.layout.cast_const();
            assert!(PJRT_Layouts_MemoryLayout_Serialize(ptr::addr_of_mut!(lser).cast()).is_null());
            let ser_slice = std::slice::from_raw_parts(
                lser.serialized_bytes.cast::<u8>(),
                lser.serialized_bytes_size,
            );
            assert!(ser_slice.starts_with(expected_prefix));
            assert!(ser_slice.ends_with(b"}"));
            pjrt_serialized_artifact_deleter(lser.serialized_layout);
            ldel_stride.layout = def_lay.layout;
            assert!(
                PJRT_Layouts_MemoryLayout_Destroy(ptr::addr_of_mut!(ldel_stride).cast()).is_null()
            );
        }

        assert_and_free_pjrt_error(PJRT_Layouts_Executable_GetOutputLayouts(ptr::null_mut()), 3);
        let mut bad_elay = PJRT_Layouts_PJRT_Executable_Layouts_Args {
            struct_size: 8,
            extension_start: ptr::null_mut(),
            executable: exec_ptr,
            num_layouts: 0,
            layouts: ptr::null(),
        };
        assert_and_free_pjrt_error(
            PJRT_Layouts_Executable_GetOutputLayouts(ptr::addr_of_mut!(bad_elay).cast()),
            3,
        );
        bad_elay.struct_size = 32;
        bad_elay.executable = ptr::null_mut();
        assert!(
            PJRT_Layouts_Executable_GetOutputLayouts(ptr::addr_of_mut!(bad_elay).cast()).is_null()
        );

        let mut rb_null = PJRT_RawBuffer_CreateViewOfDeviceBuffer_Args {
            struct_size: size_of::<PJRT_RawBuffer_CreateViewOfDeviceBuffer_Args>(),
            extension_start: ptr::null_mut(),
            buffer: ptr::null_mut(),
            raw_buffer_out: ptr::null_mut(),
        };
        assert_and_free_pjrt_error(
            PJRT_RawBuffer_CreateRawAliasOfBuffer(ptr::addr_of_mut!(rb_null).cast()),
            3,
        );
        rb_null.buffer = test_buf;
        assert!(PJRT_RawBuffer_CreateRawAliasOfBuffer(ptr::addr_of_mut!(rb_null).cast()).is_null());
        let rb = rb_null.raw_buffer_out;
        let mut cp_null = PJRT_RawBuffer_CopyRaw_Args {
            struct_size: size_of::<PJRT_RawBuffer_CopyRaw_Args>(),
            extension_start: ptr::null_mut(),
            buffer: rb,
            host_ptr: ptr::null_mut(),
            offset: 0,
            transfer_size: 4,
            event: ptr::null_mut(),
        };
        assert_and_free_pjrt_error(
            PJRT_RawBuffer_CopyRawHostToDevice(ptr::addr_of_mut!(cp_null).cast()),
            3,
        );
        assert_and_free_pjrt_error(
            PJRT_RawBuffer_CopyRawDeviceToHost(ptr::addr_of_mut!(cp_null).cast()),
            3,
        );
        let mut rb_del = PJRT_RawBuffer_Destroy_Args {
            struct_size: size_of::<PJRT_RawBuffer_Destroy_Args>(),
            extension_start: ptr::null_mut(),
            raw_buffer: rb,
        };
        assert!(PJRT_RawBuffer_Destroy(ptr::addr_of_mut!(rb_del).cast()).is_null());

        // 5. Collectives & CrossHostTransfers remaining branches
        let mut col_del = PJRT_Collectives_Destroy_Args {
            struct_size: size_of::<PJRT_Collectives_Destroy_Args>(),
            extension_start: ptr::null_mut(),
            collectives: ptr::null_mut(),
        };
        assert!(PJRT_Collectives_Destroy(ptr::addr_of_mut!(col_del).cast()).is_null());

        let mut cc_single = PJRT_Collectives_CreateCommunicator_Args {
            struct_size: size_of::<PJRT_Collectives_CreateCommunicator_Args>(),
            extension_start: ptr::null_mut(),
            collectives: ptr::null_mut(),
            device_ids: ptr::null(),
            num_devices: 0,
            communicator: ptr::null_mut(),
        };
        assert!(PJRT_Collectives_CreateCommunicator(ptr::addr_of_mut!(cc_single).cast()).is_null());
        let scomm = cc_single.communicator;
        let out_b = upload_f32_buffer(client, &[0.0, 0.0, 0.0, 0.0]);
        for op_code in [0_i32, 1, 2, 3, 99] {
            let mut ar_s = PJRT_Communicator_AllReduce_Args {
                struct_size: size_of::<PJRT_Communicator_AllReduce_Args>(),
                extension_start: ptr::null_mut(),
                communicator: scomm,
                send_buffer: test_buf,
                recv_buffer: out_b,
                reduction_op: op_code,
                pad: 0,
                count: 4,
                event: ptr::null_mut(),
            };
            let err = PJRT_Communicator_AllReduce(ptr::addr_of_mut!(ar_s).cast());
            if op_code == 99 {
                assert_and_free_pjrt_error(err, 3);
            } else {
                assert!(err.is_null());
                drop(Box::from_raw(ar_s.event));
            }
        }
        let mut cp_empty = PJRT_Communicator_CollectivePermute_Args {
            struct_size: size_of::<PJRT_Communicator_CollectivePermute_Args>(),
            extension_start: ptr::null_mut(),
            communicator: scomm,
            send_buffer: test_buf,
            recv_buffer: out_b,
            target_ranks: ptr::null(),
            count: 0,
            event: ptr::null_mut(),
        };
        assert!(PJRT_Communicator_CollectivePermute(ptr::addr_of_mut!(cp_empty).cast()).is_null());
        drop(Box::from_raw(cp_empty.event));
        let bad_pair = [0_i32, 99];
        cp_empty.target_ranks = bad_pair.as_ptr();
        cp_empty.count = 2;
        assert_and_free_pjrt_error(
            PJRT_Communicator_CollectivePermute(ptr::addr_of_mut!(cp_empty).cast()),
            3,
        );
        let mut scomm_del = PJRT_Communicator_Destroy_Args {
            struct_size: size_of::<PJRT_Communicator_Destroy_Args>(),
            extension_start: ptr::null_mut(),
            communicator: scomm,
        };
        assert!(PJRT_Communicator_Destroy(ptr::addr_of_mut!(scomm_del).cast()).is_null());

        let xh_null = PJRT_CrossHostTransfers_Args {
            struct_size: size_of::<PJRT_CrossHostTransfers_Args>(),
            extension_start: ptr::null_mut(),
            client,
            buffers: ptr::null(),
            num_buffers: 0,
            transfer_key: 0,
            out_event: ptr::null_mut(),
        };
        let mut xh_n1 = xh_null;
        assert_and_free_pjrt_error(
            PJRT_CrossHostTransfers_SendBuffers(ptr::addr_of_mut!(xh_n1).cast()),
            3,
        );
        let mut xh_n2 = xh_null;
        assert_and_free_pjrt_error(
            PJRT_CrossHostTransfers_ReceiveBuffers(ptr::addr_of_mut!(xh_n2).cast()),
            3,
        );

        let recv_bufs = [out_b];
        let mut xh_recv_first = PJRT_CrossHostTransfers_Args {
            struct_size: size_of::<PJRT_CrossHostTransfers_Args>(),
            extension_start: ptr::null_mut(),
            client,
            buffers: recv_bufs.as_ptr(),
            num_buffers: 1,
            transfer_key: 9090,
            out_event: ptr::null_mut(),
        };
        assert!(
            PJRT_CrossHostTransfers_ReceiveBuffers(ptr::addr_of_mut!(xh_recv_first).cast())
                .is_null()
        );
        let recv_ev = xh_recv_first.out_event;
        assert!(!recv_ev.is_null());

        let send_bufs = [test_buf];
        let mut xh_send_second = PJRT_CrossHostTransfers_Args {
            struct_size: size_of::<PJRT_CrossHostTransfers_Args>(),
            extension_start: ptr::null_mut(),
            client,
            buffers: send_bufs.as_ptr(),
            num_buffers: 1,
            transfer_key: 9090,
            out_event: ptr::null_mut(),
        };
        assert!(
            PJRT_CrossHostTransfers_SendBuffers(ptr::addr_of_mut!(xh_send_second).cast()).is_null()
        );
        let mut ev_del_send = PJRT_Event_Destroy_Args {
            struct_size: size_of::<PJRT_Event_Destroy_Args>(),
            extension_start: ptr::null_mut(),
            event: xh_send_second.out_event,
        };
        assert!(PJRT_Event_Destroy(ptr::addr_of_mut!(ev_del_send).cast()).is_null());
        let mut ev_del = PJRT_Event_Destroy_Args {
            struct_size: size_of::<PJRT_Event_Destroy_Args>(),
            extension_start: ptr::null_mut(),
            event: recv_ev,
        };
        assert!(PJRT_Event_Destroy(ptr::addr_of_mut!(ev_del).cast()).is_null());

        // Use `dummy_xh_desc_cb` via `CrossHostTransferRegistry` callback registration check
        let mut desc_bytes_seen = 0_usize;
        dummy_xh_desc_cb(
            c"tag".as_ptr(),
            3,
            ptr::addr_of_mut!(desc_bytes_seen).cast(),
        );
        assert_eq!(desc_bytes_seen, 3);

        // 6. PLUGIN_Profiler remaining functions (`Error_*`, `Consume`, `ConsumeResult_Destroy`, `Serialize`, negotiated wrappers)
        let prof_err = PJRT_Error_From_Code_Profiler_Helper();
        let mut perr_msg = PLUGIN_Profiler_Error_Message_Args {
            struct_size: size_of::<PLUGIN_Profiler_Error_Message_Args>(),
            extension_start: ptr::null_mut(),
            error: prof_err,
            message: ptr::null(),
            message_size: 0,
        };
        assert!(PLUGIN_Profiler_Error_Message(ptr::addr_of_mut!(perr_msg).cast()).is_null());
        assert!(perr_msg.message_size > 0);
        perr_msg.error = ptr::null();
        assert!(PLUGIN_Profiler_Error_Message(ptr::addr_of_mut!(perr_msg).cast()).is_null());

        let mut perr_code = PLUGIN_Profiler_Error_GetCode_Args {
            struct_size: size_of::<PLUGIN_Profiler_Error_GetCode_Args>(),
            extension_start: ptr::null_mut(),
            error: prof_err,
            code: 0,
            pad: 0,
        };
        assert!(PLUGIN_Profiler_Error_GetCode(ptr::addr_of_mut!(perr_code).cast()).is_null());
        perr_code.error = ptr::null();
        assert!(PLUGIN_Profiler_Error_GetCode(ptr::addr_of_mut!(perr_code).cast()).is_null());

        let mut perr_del = PLUGIN_Profiler_Error_Destroy_Args {
            struct_size: size_of::<PLUGIN_Profiler_Error_Destroy_Args>(),
            extension_start: ptr::null_mut(),
            error: prof_err,
        };
        assert!(PLUGIN_Profiler_Error_Destroy(ptr::addr_of_mut!(perr_del).cast()).is_null());
        perr_del.error = ptr::null_mut();
        assert!(PLUGIN_Profiler_Error_Destroy(ptr::addr_of_mut!(perr_del).cast()).is_null());

        let mut p_cons = PLUGIN_Profiler_Consume_Args {
            struct_size: size_of::<PLUGIN_Profiler_Consume_Args>(),
            profiler: ptr::null_mut(),
            result: ptr::null_mut(),
        };
        assert!(PLUGIN_Profiler_Consume(ptr::addr_of_mut!(p_cons).cast()).is_null());
        let mut p_ser = PLUGIN_Profiler_Serialize_Args {
            struct_size: size_of::<PLUGIN_Profiler_Serialize_Args>(),
            profiler: ptr::null_mut(),
            result: p_cons.result.cast_const(),
            buffer: ptr::null(),
            size_in_bytes: 0,
        };
        assert!(PLUGIN_Profiler_Serialize(ptr::addr_of_mut!(p_ser).cast()).is_null());
        let mut p_cdel = PLUGIN_Profiler_ConsumeResult_Destroy_Args {
            struct_size: size_of::<PLUGIN_Profiler_ConsumeResult_Destroy_Args>(),
            result: p_cons.result,
        };
        assert!(PLUGIN_Profiler_ConsumeResult_Destroy(ptr::addr_of_mut!(p_cdel).cast()).is_null());

        // Exercise negotiated_profiler_* wrappers through `NEGOTIATED_EXT_PROFILER`
        let p_api = &*profiler::NEGOTIATED_EXT_PROFILER.profiler_api;
        let mut pc_words = [32_usize, 0, 0, 0];
        assert!((p_api.create)(pc_words.as_mut_ptr().cast()).is_null());
        let p_inst = pc_words[3];
        let mut ps_words = [16_usize, p_inst];
        assert!((p_api.start)(ps_words.as_mut_ptr().cast()).is_null());
        assert!((p_api.stop)(ps_words.as_mut_ptr().cast()).is_null());
        let mut pcd_words = [32_usize, p_inst, 0, 0];
        assert!((p_api.collect_data)(pcd_words.as_mut_ptr().cast()).is_null());
        assert!((p_api.destroy)(ps_words.as_mut_ptr().cast()).is_null());
        let mut pe_msg = PLUGIN_Profiler_Error_Message_Args {
            struct_size: size_of::<PLUGIN_Profiler_Error_Message_Args>(),
            extension_start: ptr::null_mut(),
            error: ptr::null(),
            message: ptr::null(),
            message_size: 0,
        };
        assert!((p_api.error_message)(ptr::addr_of_mut!(pe_msg).cast()).is_null());
        let mut pe_code = PLUGIN_Profiler_Error_GetCode_Args {
            struct_size: size_of::<PLUGIN_Profiler_Error_GetCode_Args>(),
            extension_start: ptr::null_mut(),
            error: ptr::null(),
            code: 0,
            pad: 0,
        };
        assert!((p_api.error_get_code)(ptr::addr_of_mut!(pe_code).cast()).is_null());
        let mut pe_del = PLUGIN_Profiler_Error_Destroy_Args {
            struct_size: size_of::<PLUGIN_Profiler_Error_Destroy_Args>(),
            extension_start: ptr::null_mut(),
            error: ptr::null_mut(),
        };
        assert!((p_api.error_destroy)(ptr::addr_of_mut!(pe_del).cast()).is_null());

        let mut ex_del = crate::pjrt_types::PJRT_Executable_Destroy_Args {
            struct_size: size_of::<crate::pjrt_types::PJRT_Executable_Destroy_Args>(),
            extension_start: ptr::null_mut(),
            executable: exec_ptr,
        };
        assert!(
            crate::pjrt_executable_api::PJRT_Executable_Destroy(ptr::addr_of_mut!(ex_del).cast())
                .is_null()
        );

        for b in [test_buf, out_b] {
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
}
