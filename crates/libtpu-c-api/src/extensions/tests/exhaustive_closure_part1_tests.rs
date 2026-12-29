//! Exhaustive edge and error contracts for collectives, FFI, compiler, executable, and memory.

#![allow(
    clippy::cognitive_complexity,
    clippy::too_many_lines,
    clippy::similar_names,
    clippy::items_after_statements,
    clippy::float_cmp
)]

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

#[test]
fn test_extensions_exhaustive_edge_and_error_contracts() {
    /// Increments the stack `usize` deleter counter passed via `ptr`.
    ///
    /// # Arguments
    ///
    /// * `ptr` - Optional pointer to a mutable `usize` counter.
    ///
    /// # Safety
    ///
    /// When non-null, `ptr` must point to a valid writable `usize`.
    unsafe extern "C" fn userdata_deleter(ptr: *mut std::ffi::c_void) {
        if !ptr.is_null() {
            // SAFETY: `ptr` points to a mutable `usize` counter on the stack.
            unsafe {
                *ptr.cast::<usize>() += 1;
            }
        }
    }
    /// Frees any passed `PJRT_Error*` and increments the stack `usize` callback counter.
    ///
    /// # Arguments
    ///
    /// * `err` - Optional `PJRT_Error*` status returned by the transfer.
    /// * `user_arg` - Optional pointer to a mutable `usize` counter.
    ///
    /// # Safety
    ///
    /// `err` must be null or a valid `PJRT_Error*`, and `user_arg` must be null or a valid `usize*`.
    unsafe extern "C" fn cross_host_ready_cb(
        err: *mut PJRT_Error,
        user_arg: *mut std::ffi::c_void,
    ) {
        if !err.is_null() {
            let mut ed = PJRT_Error_Destroy_Args {
                struct_size: size_of::<PJRT_Error_Destroy_Args>(),
                extension_start: ptr::null_mut(),
                error: err,
            };
            // SAFETY: Valid `PJRT_Error_Destroy_Args`.
            unsafe {
                PJRT_Error_Destroy(ptr::addr_of_mut!(ed).cast());
            }
        }
        if !user_arg.is_null() {
            // SAFETY: `user_arg` points to a stack `usize` counter.
            unsafe {
                *user_arg.cast::<usize>() += 1;
            }
        }
    }

    // SAFETY: Exercising typed FFI contracts across all PJRT extensions.
    unsafe {
        let mut cc = PJRT_Client_Create_Args {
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
        assert!(PJRT_Client_Create(ptr::addr_of_mut!(cc).cast()).is_null());
        let client = cc.client;

        // 1. Collectives: 3-rank group allocation, element_type/op errors, & MakeReceiveBuffers + async CrossHostTransfers
        let dev_ids_3 = [0_i32, 1_i32, 2_i32];
        let mut comms_3 = [ptr::null_mut(); 3];
        for slot in &mut comms_3 {
            let mut c_args = PJRT_Collectives_CreateCommunicator_Args {
                struct_size: size_of::<PJRT_Collectives_CreateCommunicator_Args>(),
                extension_start: ptr::null_mut(),
                collectives: client.cast(),
                device_ids: dev_ids_3.as_ptr(),
                num_devices: 3,
                communicator: ptr::null_mut(),
            };
            assert!(
                PJRT_Collectives_CreateCommunicator(ptr::addr_of_mut!(c_args).cast()).is_null()
            );
            *slot = c_args.communicator;
        }
        let mut single_comm_args = PJRT_Collectives_CreateCommunicator_Args {
            struct_size: size_of::<PJRT_Collectives_CreateCommunicator_Args>(),
            extension_start: ptr::null_mut(),
            collectives: client.cast(),
            device_ids: ptr::null(),
            num_devices: 0,
            communicator: ptr::null_mut(),
        };
        assert!(
            PJRT_Collectives_CreateCommunicator(ptr::addr_of_mut!(single_comm_args).cast())
                .is_null()
        );
        let comm1 = single_comm_args.communicator;

        let b_in = upload_f32_buffer(client, &[1.0, 2.0, 3.0, 4.0]);
        let b_out = upload_f32_buffer(client, &[0.0; 4]);
        let b_big = upload_f32_buffer(client, &[1.0; 8]);

        let mut ar_bad = PJRT_Communicator_AllReduce_Args {
            struct_size: size_of::<PJRT_Communicator_AllReduce_Args>(),
            extension_start: ptr::null_mut(),
            communicator: comm1,
            send_buffer: b_in,
            recv_buffer: b_out,
            reduction_op: 99,
            pad: 0,
            count: 4,
            event: ptr::null_mut(),
        };
        assert_and_free_pjrt_error(
            PJRT_Communicator_AllReduce(ptr::addr_of_mut!(ar_bad).cast()),
            3,
        );
        ar_bad.reduction_op = 0;
        ar_bad.recv_buffer = b_in;
        assert!(PJRT_Communicator_AllReduce(ptr::addr_of_mut!(ar_bad).cast()).is_null());
        let mut ev_del_inp = PJRT_Event_Destroy_Args {
            struct_size: size_of::<PJRT_Event_Destroy_Args>(),
            extension_start: ptr::null_mut(),
            event: ar_bad.event,
        };
        assert!(PJRT_Event_Destroy(ptr::addr_of_mut!(ev_del_inp).cast()).is_null());
        ar_bad.communicator = comms_3[0];
        ar_bad.recv_buffer = b_big;
        assert_and_free_pjrt_error(
            PJRT_Communicator_AllReduce(ptr::addr_of_mut!(ar_bad).cast()),
            3,
        );
        assert_and_free_pjrt_error(
            PJRT_Communicator_ReduceScatter(ptr::addr_of_mut!(ar_bad).cast()),
            3,
        );
        ar_bad.recv_buffer = b_out;
        ar_bad.reduction_op = 99;
        assert_and_free_pjrt_error(
            PJRT_Communicator_ReduceScatter(ptr::addr_of_mut!(ar_bad).cast()),
            3,
        );

        let mut ag_bad = PJRT_Communicator_AllGather_Args {
            struct_size: size_of::<PJRT_Communicator_AllGather_Args>(),
            extension_start: ptr::null_mut(),
            communicator: comm1,
            send_buffer: b_in,
            recv_buffer: b_big,
            count: 4,
            event: ptr::null_mut(),
        };
        assert_and_free_pjrt_error(
            PJRT_Communicator_AllGather(ptr::addr_of_mut!(ag_bad).cast()),
            3,
        );

        let mut cp_bad = PJRT_Communicator_CollectivePermute_Args {
            struct_size: size_of::<PJRT_Communicator_CollectivePermute_Args>(),
            extension_start: ptr::null_mut(),
            communicator: comm1,
            send_buffer: b_in,
            recv_buffer: b_big,
            target_ranks: ptr::null(),
            count: 0,
            event: ptr::null_mut(),
        };
        assert_and_free_pjrt_error(
            PJRT_Communicator_AllToAll(ptr::addr_of_mut!(cp_bad).cast()),
            3,
        );
        assert_and_free_pjrt_error(
            PJRT_Communicator_CollectivePermute(ptr::addr_of_mut!(cp_bad).cast()),
            3,
        );
        let neg_src_ranks = [-1_i32, 0_i32];
        let neg_dst_ranks = [0_i32, -1_i32];
        cp_bad.recv_buffer = b_out;
        cp_bad.target_ranks = neg_src_ranks.as_ptr();
        cp_bad.count = 2;
        assert_and_free_pjrt_error(
            PJRT_Communicator_CollectivePermute(ptr::addr_of_mut!(cp_bad).cast()),
            3,
        );
        cp_bad.target_ranks = neg_dst_ranks.as_ptr();
        assert_and_free_pjrt_error(
            PJRT_Communicator_CollectivePermute(ptr::addr_of_mut!(cp_bad).cast()),
            3,
        );
        let odd_ranks = [0_i32];
        cp_bad.target_ranks = odd_ranks.as_ptr();
        cp_bad.count = 1;
        assert_and_free_pjrt_error(
            PJRT_Communicator_CollectivePermute(ptr::addr_of_mut!(cp_bad).cast()),
            3,
        );
        cp_bad.count = 0;
        assert!(PJRT_Communicator_CollectivePermute(ptr::addr_of_mut!(cp_bad).cast()).is_null());
        let mut ev_del_cp = PJRT_Event_Destroy_Args {
            struct_size: size_of::<PJRT_Event_Destroy_Args>(),
            extension_start: ptr::null_mut(),
            event: cp_bad.event,
        };
        assert!(PJRT_Event_Destroy(ptr::addr_of_mut!(ev_del_cp).cast()).is_null());
        cp_bad.target_ranks = ptr::null();
        assert!(PJRT_Communicator_CollectivePermute(ptr::addr_of_mut!(cp_bad).cast()).is_null());
        ev_del_cp.event = cp_bad.event;
        assert!(PJRT_Event_Destroy(ptr::addr_of_mut!(ev_del_cp).cast()).is_null());

        // MakeReceiveBuffers error branches + auto-allocation + async receive-before-send rendez-vous
        let mut xh_mr_err = PJRT_CrossHostTransfers_Args {
            struct_size: size_of::<PJRT_CrossHostTransfers_Args>(),
            extension_start: ptr::null_mut(),
            client: ptr::null_mut(),
            buffers: ptr::null(),
            num_buffers: 0,
            transfer_key: 0,
            out_event: ptr::null_mut(),
        };
        assert_and_free_pjrt_error(
            PJRT_CrossHostTransfers_MakeReceiveBuffers(ptr::addr_of_mut!(xh_mr_err).cast()),
            3,
        );
        xh_mr_err.client = client;
        assert_and_free_pjrt_error(
            PJRT_CrossHostTransfers_MakeReceiveBuffers(ptr::addr_of_mut!(xh_mr_err).cast()),
            3,
        );

        let mut mr_slots: [*mut PJRT_Buffer; 2] = [ptr::null_mut(), b_out];
        let mut xh_mrecv = PJRT_CrossHostTransfers_Args {
            struct_size: size_of::<PJRT_CrossHostTransfers_Args>(),
            extension_start: ptr::null_mut(),
            client,
            buffers: mr_slots.as_mut_ptr().cast_const(),
            num_buffers: 2,
            transfer_key: 777_888,
            out_event: ptr::null_mut(),
        };
        assert!(
            PJRT_CrossHostTransfers_MakeReceiveBuffers(ptr::addr_of_mut!(xh_mrecv).cast())
                .is_null()
        );
        assert!(!mr_slots[0].is_null());
        let pending_ev = xh_mrecv.out_event;
        assert!(!pending_ev.is_null());
        let mut rdy_count = 0_usize;
        let mut on_rdy = crate::pjrt_types::PJRT_Event_OnReady_Args {
            struct_size: size_of::<crate::pjrt_types::PJRT_Event_OnReady_Args>(),
            extension_start: ptr::null_mut(),
            event: pending_ev,
            callback: Some(cross_host_ready_cb),
            user_arg: ptr::addr_of_mut!(rdy_count).cast(),
        };
        assert!(crate::PJRT_Event_OnReady(ptr::addr_of_mut!(on_rdy).cast()).is_null());

        let send_2 = [b_in, b_in];
        let mut xh_send = PJRT_CrossHostTransfers_Args {
            struct_size: size_of::<PJRT_CrossHostTransfers_Args>(),
            extension_start: ptr::null_mut(),
            client,
            buffers: send_2.as_ptr(),
            num_buffers: 2,
            transfer_key: 777_888,
            out_event: ptr::null_mut(),
        };
        assert!(PJRT_CrossHostTransfers_SendBuffers(ptr::addr_of_mut!(xh_send).cast()).is_null());
        assert_eq!(rdy_count, 1);
        for ev_p in [pending_ev, xh_send.out_event] {
            let mut ed = PJRT_Event_Destroy_Args {
                struct_size: size_of::<PJRT_Event_Destroy_Args>(),
                extension_start: ptr::null_mut(),
                event: ev_p,
            };
            assert!(PJRT_Event_Destroy(ptr::addr_of_mut!(ed).cast()).is_null());
        }
        let mut bd_mr0 = PJRT_Buffer_Destroy_Args {
            struct_size: size_of::<PJRT_Buffer_Destroy_Args>(),
            extension_start: ptr::null_mut(),
            buffer: mr_slots[0],
        };
        assert!(PJRT_Buffer_Destroy(ptr::addr_of_mut!(bd_mr0).cast()).is_null());

        for c_ptr in [comms_3[0], comms_3[1], comms_3[2], comm1] {
            let mut c_del = PJRT_Communicator_Destroy_Args {
                struct_size: size_of::<PJRT_Communicator_Destroy_Args>(),
                extension_start: ptr::null_mut(),
                communicator: c_ptr,
            };
            assert!(PJRT_Communicator_Destroy(ptr::addr_of_mut!(c_del).cast()).is_null());
        }

        // 2. Compiler: XlaTransform UTF-8/empty errors, PhaseCompile unknown phase, Relocatables, Triton & FFI edge branches
        let bad_utf8 = [0xff_u8, 0xfe_u8];
        let mut xt_reg = PJRT_XlaTransform_Register_Args {
            struct_size: size_of::<PJRT_XlaTransform_Register_Args>(),
            extension_start: ptr::null_mut(),
            name: ptr::null(),
            name_size: 0,
            transform_fn: 1,
        };
        assert_and_free_pjrt_error(
            PJRT_XlaTransform_Register(ptr::addr_of_mut!(xt_reg).cast()),
            3,
        );
        xt_reg.name = c"x".as_ptr();
        xt_reg.name_size = 0;
        assert_and_free_pjrt_error(
            PJRT_XlaTransform_Register(ptr::addr_of_mut!(xt_reg).cast()),
            3,
        );
        xt_reg.name = bad_utf8.as_ptr().cast();
        xt_reg.name_size = bad_utf8.len();
        assert_and_free_pjrt_error(
            PJRT_XlaTransform_Register(ptr::addr_of_mut!(xt_reg).cast()),
            3,
        );
        xt_reg.name = c"   ".as_ptr();
        xt_reg.name_size = 3;
        assert_and_free_pjrt_error(
            PJRT_XlaTransform_Register(ptr::addr_of_mut!(xt_reg).cast()),
            3,
        );

        let bad_phase_cstr = [0xff_u8, 0x00_u8];
        let mut run_unk = PJRT_PhaseCompile_RunPhase_Args {
            struct_size: size_of::<PJRT_PhaseCompile_RunPhase_Args>(),
            extension_start: ptr::null_mut(),
            phase_compiler: ptr::null_mut(),
            input_bytes: ptr::null(),
            input_size: 0,
            phase_name: c"unknown_phase_xyz".as_ptr(),
            output_status: 0,
        };
        assert!(PJRT_PhaseCompile_RunPhase(ptr::addr_of_mut!(run_unk).cast()).is_null());
        run_unk.phase_name = bad_phase_cstr.as_ptr().cast();
        assert!(PJRT_PhaseCompile_RunPhase(ptr::addr_of_mut!(run_unk).cast()).is_null());

        let mut ctr_null = PJRT_PhaseCompile_CompileToRelocatable_Args {
            struct_size: size_of::<PJRT_PhaseCompile_CompileToRelocatable_Args>(),
            extension_start: ptr::null_mut(),
            phase_compiler: ptr::null(),
            client: ptr::null_mut(),
            program: ptr::null(),
            compile_options: ptr::null(),
            compile_options_size: 0,
            topology: ptr::null(),
            relocatables: ptr::null(),
            num_relocatables: 0,
            relocatables_buffer: ptr::null_mut(),
        };
        assert_and_free_pjrt_error(
            PJRT_PhaseCompile_CompileToRelocatable(ptr::addr_of_mut!(ctr_null).cast()),
            3,
        );
        let mut empty_prog = PJRT_Program {
            struct_size: size_of::<PJRT_Program>(),
            extension_start: ptr::null_mut(),
            code: ptr::null_mut(),
            code_size: 0,
            format: ptr::null(),
            format_size: 0,
        };
        ctr_null.program = ptr::addr_of!(empty_prog);
        assert_and_free_pjrt_error(
            PJRT_PhaseCompile_CompileToRelocatable(ptr::addr_of_mut!(ctr_null).cast()),
            3,
        );
        let mut mlir_code = b"module @rel { func.func @main(%arg0: tensor<4xf32>, %arg1: tensor<4xf32>) -> tensor<4xf32> { %0 = stablehlo.add %arg0, %arg1 : tensor<4xf32> return %0 : tensor<4xf32> } }".to_vec();
        empty_prog.code = mlir_code.as_mut_ptr().cast();
        empty_prog.code_size = 0;
        ctr_null.program = ptr::addr_of!(empty_prog);
        assert_and_free_pjrt_error(
            PJRT_PhaseCompile_CompileToRelocatable(ptr::addr_of_mut!(ctr_null).cast()),
            3,
        );
        empty_prog.code_size = mlir_code.len();
        empty_prog.format = bad_utf8.as_ptr().cast();
        empty_prog.format_size = bad_utf8.len();
        ctr_null.program = ptr::addr_of!(empty_prog);
        let dummy_opts = [0x1a_u8, 0x00_u8];
        ctr_null.compile_options = dummy_opts.as_ptr().cast();
        ctr_null.compile_options_size = dummy_opts.len();
        assert!(
            PJRT_PhaseCompile_CompileToRelocatable(ptr::addr_of_mut!(ctr_null).cast()).is_null()
        );
        let rel1 = *ctr_null.relocatables;
        let rel1_buf = ctr_null.relocatables_buffer;

        empty_prog.format = ptr::null();
        empty_prog.format_size = 0;
        ctr_null.program = ptr::addr_of!(empty_prog);
        ctr_null.compile_options = ptr::null();
        ctr_null.compile_options_size = 0;
        assert!(
            PJRT_PhaseCompile_CompileToRelocatable(ptr::addr_of_mut!(ctr_null).cast()).is_null()
        );
        let rel2 = *ctr_null.relocatables;
        let rel2_buf = ctr_null.relocatables_buffer;

        // Relocatable Name unregistered error
        let mut r_name_bad = PJRT_Relocatable_StringQuery_Args {
            struct_size: size_of::<PJRT_Relocatable_StringQuery_Args>(),
            extension_start: ptr::null_mut(),
            relocatable: ptr::null(),
            value_ptr: ptr::null(),
            value_size: 0,
        };
        assert_and_free_pjrt_error(
            PJRT_Relocatable_Name(ptr::addr_of_mut!(r_name_bad).cast()),
            3,
        );

        let bad_rel_bytes = b"corrupt_relocatable";
        let mut drel_bad = PJRT_PhaseCompile_DeserializeRelocatable_Args {
            struct_size: size_of::<PJRT_PhaseCompile_DeserializeRelocatable_Args>(),
            extension_start: ptr::null_mut(),
            phase_compiler: ptr::null(),
            serialized_relocatable: bad_rel_bytes.as_ptr().cast(),
            serialized_relocatable_size: bad_rel_bytes.len(),
            relocatable: ptr::null_mut(),
        };
        assert_and_free_pjrt_error(
            PJRT_PhaseCompile_DeserializeRelocatable(ptr::addr_of_mut!(drel_bad).cast()),
            13,
        );

        let link_null0 = [ptr::null_mut::<crate::pjrt_types::PJRT_Relocatable>()];
        let mut lnk_args = PJRT_PhaseCompile_LinkRelocatables_Args {
            struct_size: size_of::<PJRT_PhaseCompile_LinkRelocatables_Args>(),
            extension_start: ptr::null_mut(),
            phase_compiler: ptr::null(),
            relocatables: link_null0.as_ptr(),
            num_relocatables: 1,
            program: ptr::null(),
            compile_options: ptr::null(),
            compile_options_size: 0,
            topology: ptr::null(),
            executable: ptr::null_mut(),
        };
        assert_and_free_pjrt_error(
            PJRT_PhaseCompile_LinkRelocatables(ptr::addr_of_mut!(lnk_args).cast()),
            3,
        );
        let link_null1 = [rel1, ptr::null_mut()];
        lnk_args.relocatables = link_null1.as_ptr();
        lnk_args.num_relocatables = 2;
        assert_and_free_pjrt_error(
            PJRT_PhaseCompile_LinkRelocatables(ptr::addr_of_mut!(lnk_args).cast()),
            3,
        );
        let link_two = [rel1, rel2];
        lnk_args.relocatables = link_two.as_ptr();
        assert!(PJRT_PhaseCompile_LinkRelocatables(ptr::addr_of_mut!(lnk_args).cast()).is_null());
        let mut ex_del = crate::pjrt_types::PJRT_Executable_Destroy_Args {
            struct_size: size_of::<crate::pjrt_types::PJRT_Executable_Destroy_Args>(),
            extension_start: ptr::null_mut(),
            executable: lnk_args.executable,
        };
        assert!(crate::PJRT_Executable_Destroy(ptr::addr_of_mut!(ex_del).cast()).is_null());

        for r_ptr in [rel1, rel2] {
            let mut r_del = PJRT_Relocatable_Destroy_Args {
                struct_size: size_of::<PJRT_Relocatable_Destroy_Args>(),
                extension_start: ptr::null_mut(),
                relocatable: r_ptr,
            };
            assert!(PJRT_Relocatable_Destroy(ptr::addr_of_mut!(r_del).cast()).is_null());
        }
        for b_ptr in [rel1_buf, rel2_buf] {
            let mut b_del = PJRT_PhaseCompile_Destroy_Args {
                struct_size: size_of::<PJRT_PhaseCompile_Destroy_Args>(),
                extension_start: ptr::null_mut(),
                handle: b_ptr,
            };
            assert!(PJRT_PhaseCompile_CBuffersDestroy(ptr::addr_of_mut!(b_del).cast()).is_null());
        }

        for (bad_ttir, exp_code) in [
            (bad_utf8.as_slice(), 13_i32),
            (b"module".as_slice(), 13_i32),
            (b"module { func.func @k() {".as_slice(), 13_i32),
            (b"unrecognized_syntax".as_slice(), 13_i32),
        ] {
            let mut tc_bad = PJRT_Triton_Compile_Args {
                struct_size: size_of::<PJRT_Triton_Compile_Args>(),
                extension_start: ptr::null_mut(),
                module: bad_ttir.as_ptr().cast(),
                module_size: bad_ttir.len(),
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
                PJRT_Triton_Compile(ptr::addr_of_mut!(tc_bad).cast()),
                exp_code,
            );
        }
        PJRT_Triton_FreeAsm(ptr::null(), 0);
        let valid_ttir = b"module { tt.func @k() { tt.return } }";
        let mut tc_ok = PJRT_Triton_Compile_Args {
            struct_size: size_of::<PJRT_Triton_Compile_Args>(),
            extension_start: ptr::null_mut(),
            module: valid_ttir.as_ptr().cast(),
            module_size: valid_ttir.len(),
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
        assert!(PJRT_Triton_Compile(ptr::addr_of_mut!(tc_ok).cast()).is_null());
        PJRT_Triton_FreeAsm(tc_ok.out_asm, tc_ok.out_asm_size);

        let mut tid_null = [40_usize, 0, 0, 0, 0, 0];
        assert!(PJRT_FFI_TypeID_Register(tid_null.as_mut_ptr().cast()).is_null());

        let mut del_calls = 0_usize;
        let mut ud40 = PJRT_FFI_UserData_Add_Args {
            struct_size: 40,
            extension_start: ptr::null_mut(),
            context: ptr::null_mut(),
            type_id: 1,
            data: ptr::addr_of_mut!(del_calls).cast(),
            deleter: Some(userdata_deleter),
        };
        assert!(PJRT_FFI_UserData_Add(ptr::addr_of_mut!(ud40).cast()).is_null());
        assert_eq!(del_calls, 0);
        ud40.struct_size = 48;
        assert!(PJRT_FFI_UserData_Add(ptr::addr_of_mut!(ud40).cast()).is_null());
        assert_eq!(del_calls, 1);
        ud40.data = ptr::null_mut();
        assert!(PJRT_FFI_UserData_Add(ptr::addr_of_mut!(ud40).cast()).is_null());
        ud40.deleter = None;
        assert!(PJRT_FFI_UserData_Add(ptr::addr_of_mut!(ud40).cast()).is_null());
        ud40.struct_size = 8;
        assert_and_free_pjrt_error(PJRT_FFI_UserData_Add(ptr::addr_of_mut!(ud40).cast()), 3);

        let mut rh = PJRT_FFI_Register_Handler_Args {
            struct_size: 52,
            extension_start: ptr::null_mut(),
            target_name: ptr::null(),
            target_name_size: 0,
            handler: None,
            platform_name: ptr::null(),
            platform_name_size: 0,
            traits: 0,
            pad: 0,
        };
        assert!(PJRT_FFI_Register_Handler(ptr::addr_of_mut!(rh).cast()).is_null());
        rh.struct_size = 64;
        rh.target_name = c"op".as_ptr();
        rh.target_name_size = 0;
        assert!(PJRT_FFI_Register_Handler(ptr::addr_of_mut!(rh).cast()).is_null());
        rh.struct_size = 8;
        assert_and_free_pjrt_error(PJRT_FFI_Register_Handler(ptr::addr_of_mut!(rh).cast()), 3);

        // 3. Executable: AbiVersion compatibility permutations & FromProto edge cases + SetTpuCompilationEnv corrupt proto
        let mk_rt_abi = |ver: &[u8], plat: u64| -> *mut crate::pjrt_types::PJRT_AbiVersion_Holder {
            use libtpu_core::proto::ProtoSchemaMessage as _;
            let proto = libtpu_core::proto::RuntimeAbiVersionProto {
                platform: plat,
                version: ver.to_vec(),
            }
            .encode_proto();
            let mut fp = PJRT_AbiVersion_FromProto_Args {
                struct_size: size_of::<PJRT_AbiVersion_FromProto_Args>(),
                extension_start: ptr::null_mut(),
                serialized_proto: if proto.is_empty() {
                    ptr::null()
                } else {
                    proto.as_ptr().cast()
                },
                serialized_proto_size: proto.len(),
                abi_version_out: ptr::null_mut(),
            };
            assert!(PJRT_AbiVersion_RuntimeFromProto(ptr::addr_of_mut!(fp).cast()).is_null());
            fp.abi_version_out
        };
        let mk_ex_abi = |ver: &[u8], plat: u64| -> *mut crate::pjrt_types::PJRT_AbiVersion_Holder {
            use libtpu_core::proto::ProtoSchemaMessage as _;
            let proto = libtpu_core::proto::ExecutableAbiVersionProto {
                platform: plat,
                version: ver.to_vec(),
            }
            .encode_proto();
            let mut fp = PJRT_AbiVersion_FromProto_Args {
                struct_size: size_of::<PJRT_AbiVersion_FromProto_Args>(),
                extension_start: ptr::null_mut(),
                serialized_proto: if proto.is_empty() {
                    ptr::null()
                } else {
                    proto.as_ptr().cast()
                },
                serialized_proto_size: proto.len(),
                abi_version_out: ptr::null_mut(),
            };
            assert!(PJRT_AbiVersion_ExecutableFromProto(ptr::addr_of_mut!(fp).cast()).is_null());
            fp.abi_version_out
        };

        let rt_base = mk_rt_abi(b"0.120.0-0.0.55-v5e", 0);
        let rt_diff_plat = mk_rt_abi(b"0.120.0-0.0.55-v5e", 77);
        let rt_diff_maj = mk_rt_abi(b"1.120.0-0.0.55-v5e", 0);
        let rt_diff_min = mk_rt_abi(b"0.119.0-0.0.54-v5e", 0);
        let rt_diff_gen = mk_rt_abi(b"0.120.0-0.0.55-v4", 0);
        let ex_ok_055 = mk_ex_abi(b"0.120.0-0.0.55-v5e", 0);
        let ex_ok_054 = mk_ex_abi(b"0.119.0-0.0.54-v5e", 0);
        let ex_ok = mk_ex_abi(b"0.117.2-0.0.53.2-v5e", 0);
        let ex_newer_min = mk_ex_abi(b"0.125.0-v5e", 0);
        let ex_diff_maj = mk_ex_abi(b"1.120.0-v5e", 0);
        let ex_diff_plat = mk_ex_abi(b"0.120.0-v5e", 77);
        let ex_diff_gen = mk_ex_abi(b"0.120.0-v4", 0);

        for peer in [rt_base, rt_diff_plat, rt_diff_maj, rt_diff_min, rt_diff_gen] {
            let mut cmp = PJRT_AbiVersion_IsCompatible_Args {
                struct_size: size_of::<PJRT_AbiVersion_IsCompatible_Args>(),
                extension_start: ptr::null_mut(),
                abi_version: rt_base,
                other_abi_version: peer,
                is_compatible_out: 99,
            };
            assert!(
                PJRT_AbiVersion_RuntimeCompatibleWithRuntime(ptr::addr_of_mut!(cmp).cast())
                    .is_null()
            );
        }
        for (ex_peer, expected_compat) in [
            (ex_ok_055, 1_usize),
            (ex_ok_054, 1_usize),
            (ex_ok, 1_usize),
            (ex_newer_min, 0_usize),
            (ex_diff_maj, 0_usize),
            (ex_diff_plat, 0_usize),
            (ex_diff_gen, 0_usize),
        ] {
            let mut cmp = PJRT_AbiVersion_IsCompatible_Args {
                struct_size: size_of::<PJRT_AbiVersion_IsCompatible_Args>(),
                extension_start: ptr::null_mut(),
                abi_version: rt_base,
                other_abi_version: ex_peer,
                is_compatible_out: 99,
            };
            assert!(
                PJRT_AbiVersion_RuntimeCompatibleWithExecutable(ptr::addr_of_mut!(cmp).cast())
                    .is_null()
            );
            assert_eq!(cmp.is_compatible_out, expected_compat);
        }

        let corrupt_wire = [0xff_u8; 12];
        for from_fn in [
            PJRT_AbiVersion_RuntimeFromProto,
            PJRT_AbiVersion_ExecutableFromProto,
        ] {
            let mut fp_null_nonzero = PJRT_AbiVersion_FromProto_Args {
                struct_size: size_of::<PJRT_AbiVersion_FromProto_Args>(),
                extension_start: ptr::null_mut(),
                serialized_proto: ptr::null(),
                serialized_proto_size: 4,
                abi_version_out: ptr::null_mut(),
            };
            assert_and_free_pjrt_error(from_fn(ptr::addr_of_mut!(fp_null_nonzero).cast()), 3);
            fp_null_nonzero.serialized_proto_size = 0;
            assert!(from_fn(ptr::addr_of_mut!(fp_null_nonzero).cast()).is_null());
            let mut del = PJRT_AbiVersion_Destroy_Args {
                struct_size: size_of::<PJRT_AbiVersion_Destroy_Args>(),
                extension_start: ptr::null_mut(),
                abi_version: fp_null_nonzero.abi_version_out,
            };
            assert!(PJRT_AbiVersion_RuntimeDestroy(ptr::addr_of_mut!(del).cast()).is_null());

            let mut fp_corrupt = PJRT_AbiVersion_FromProto_Args {
                struct_size: size_of::<PJRT_AbiVersion_FromProto_Args>(),
                extension_start: ptr::null_mut(),
                serialized_proto: corrupt_wire.as_ptr().cast(),
                serialized_proto_size: corrupt_wire.len(),
                abi_version_out: ptr::null_mut(),
            };
            assert_and_free_pjrt_error(from_fn(ptr::addr_of_mut!(fp_corrupt).cast()), 3);
        }

        for h in [
            rt_base,
            rt_diff_plat,
            rt_diff_maj,
            rt_diff_min,
            rt_diff_gen,
            ex_ok,
            ex_newer_min,
            ex_diff_maj,
            ex_diff_plat,
            ex_diff_gen,
        ] {
            let mut del = PJRT_AbiVersion_Destroy_Args {
                struct_size: size_of::<PJRT_AbiVersion_Destroy_Args>(),
                extension_start: ptr::null_mut(),
                abi_version: h,
            };
            assert!(PJRT_AbiVersion_RuntimeDestroy(ptr::addr_of_mut!(del).cast()).is_null());
        }

        let mut comp_code = b"module @m { func.func @main(%a: tensor<4xf32>, %b: tensor<4xf32>) -> tensor<4xf32> { %0 = stablehlo.add %a, %b : tensor<4xf32> return %0 : tensor<4xf32> } }".to_vec();
        let comp_prog = PJRT_Program {
            struct_size: size_of::<PJRT_Program>(),
            extension_start: ptr::null_mut(),
            code: comp_code.as_mut_ptr().cast(),
            code_size: comp_code.len(),
            format: c"mlir".as_ptr(),
            format_size: 4,
        };
        let mut ccomp = PJRT_Client_Compile_Args {
            struct_size: size_of::<PJRT_Client_Compile_Args>(),
            extension_start: ptr::null_mut(),
            client,
            program: ptr::addr_of!(comp_prog),
            compile_options: ptr::null(),
            compile_options_size: 0,
            executable: ptr::null_mut(),
        };
        assert!(PJRT_Client_Compile(ptr::addr_of_mut!(ccomp).cast()).is_null());
        let mut gex = crate::pjrt_types::PJRT_LoadedExecutable_GetExecutable_Args {
            struct_size: size_of::<crate::pjrt_types::PJRT_LoadedExecutable_GetExecutable_Args>(),
            extension_start: ptr::null_mut(),
            loaded_executable: ccomp.executable,
            executable: ptr::null_mut(),
        };
        assert!(
            crate::PJRT_LoadedExecutable_GetExecutable(ptr::addr_of_mut!(gex).cast()).is_null()
        );
        let exec_ptr = gex.executable;

        let mut set_env_bad = PJRT_TpuExecutable_SetTpuCompilationEnv_Args {
            struct_size: size_of::<PJRT_TpuExecutable_SetTpuCompilationEnv_Args>(),
            extension_start: ptr::null_mut(),
            executable: exec_ptr,
            serialized_env: corrupt_wire.as_ptr(),
            serialized_env_size: corrupt_wire.len(),
        };
        assert!(
            PJRT_TpuExecutable_SetTpuCompilationEnv(ptr::addr_of_mut!(set_env_bad).cast())
                .is_null()
        );
        set_env_bad.serialized_env = ptr::null();
        set_env_bad.serialized_env_size = 0;
        assert!(
            PJRT_TpuExecutable_SetTpuCompilationEnv(ptr::addr_of_mut!(set_env_bad).cast())
                .is_null()
        );

        // 4. Memory: V5p SparseCore descriptions, empty shapes layout builder, cached layouts, RawBuffer error/zero-len branches
        let empty_shapes = memory::build_layout_handles_for_shapes(&[]);
        assert_eq!(empty_shapes.len(), 1);
        let mut ld_empty = PJRT_Layouts_MemoryLayout_Destroy_Args {
            struct_size: size_of::<PJRT_Layouts_MemoryLayout_Destroy_Args>(),
            extension_start: ptr::null_mut(),
            layout: empty_shapes.first().copied().unwrap_or(ptr::null_mut()),
        };
        assert!(PJRT_Layouts_MemoryLayout_Destroy(ptr::addr_of_mut!(ld_empty).cast()).is_null());

        assert_and_free_pjrt_error(PJRT_Layouts_Executable_GetOutputLayouts(ptr::null_mut()), 3);
        let mut small_lay = [8_usize, 0, 0, 0, 0];
        assert_and_free_pjrt_error(
            PJRT_Layouts_Executable_GetOutputLayouts(small_lay.as_mut_ptr().cast()),
            3,
        );
        for _ in 0..2 {
            let mut ol32 = PJRT_Layouts_PJRT_Executable_Layouts_Args {
                struct_size: 32,
                extension_start: ptr::null_mut(),
                executable: exec_ptr,
                num_layouts: 0,
                layouts: ptr::null(),
            };
            assert!(
                PJRT_Layouts_Executable_GetOutputLayouts(ptr::addr_of_mut!(ol32).cast()).is_null()
            );
            assert!(
                PJRT_Layouts_Executable_GetParameterLayouts(ptr::addr_of_mut!(ol32).cast())
                    .is_null()
            );
        }

        let mut tc_v5p = crate::pjrt_types::PJRT_TopologyDescription_Create_Args {
            struct_size: size_of::<crate::pjrt_types::PJRT_TopologyDescription_Create_Args>(),
            extension_start: ptr::null_mut(),
            topology_name: c"tpu_v5p".as_ptr(),
            topology_name_size: 7,
            create_options: ptr::null(),
            num_options: 0,
            topology: ptr::null_mut(),
        };
        assert!(crate::PJRT_TopologyDescription_Create(ptr::addr_of_mut!(tc_v5p).cast()).is_null());
        let mut gdd = crate::pjrt_types::PJRT_TopologyDescription_GetDeviceDescriptions_Args {
            struct_size: size_of::<
                crate::pjrt_types::PJRT_TopologyDescription_GetDeviceDescriptions_Args,
            >(),
            extension_start: ptr::null_mut(),
            topology: tc_v5p.topology,
            descriptions: ptr::null(),
            num_descriptions: 0,
        };
        assert!(
            crate::PJRT_TopologyDescription_GetDeviceDescriptions(ptr::addr_of_mut!(gdd).cast())
                .is_null()
        );
        let v5p_desc = *gdd.descriptions;
        let mut md_v5p = [48_usize, 0, v5p_desc as usize, 0, 0, 0];
        assert!(PJRT_MemoryDescriptions_Get(md_v5p.as_mut_ptr().cast()).is_null());
        assert_eq!(md_v5p[4], 4);

        let high_coords = [99_i32, 99, 99];
        let mut unmatched_coord = PJRT_TpuTopology_LogiDeviceIdFromChipCoordAndIdx_Args {
            struct_size: size_of::<PJRT_TpuTopology_LogiDeviceIdFromChipCoordAndIdx_Args>(),
            extension_start: ptr::null_mut(),
            topology: tc_v5p.topology,
            coords: high_coords.as_ptr(),
            core_idx: 0,
            device_id_out: 0,
        };
        assert!(
            PJRT_TpuTopology_LogiDeviceIdFromChipCoordAndIdx(
                ptr::addr_of_mut!(unmatched_coord).cast()
            )
            .is_null()
        );

        let mut create_rb = PJRT_RawBuffer_CreateViewOfDeviceBuffer_Args {
            struct_size: size_of::<PJRT_RawBuffer_CreateViewOfDeviceBuffer_Args>(),
            extension_start: ptr::null_mut(),
            buffer: b_in,
            raw_buffer_out: ptr::null_mut(),
        };
        assert!(
            PJRT_RawBuffer_CreateRawAliasOfBuffer(ptr::addr_of_mut!(create_rb).cast()).is_null()
        );
        let rb = create_rb.raw_buffer_out;
        let dangling_rb = std::ptr::dangling_mut::<crate::pjrt_types::PJRT_RawBuffer>();

        let mut tmp_byte = [0_u8; 4];
        for bad_rb in [ptr::null_mut(), dangling_rb] {
            let mut gs = PJRT_RawBuffer_GetOnDeviceSizeInBytes_Args {
                struct_size: size_of::<PJRT_RawBuffer_GetOnDeviceSizeInBytes_Args>(),
                extension_start: ptr::null_mut(),
                raw_buffer: bad_rb,
                on_device_size_in_bytes: 0,
            };
            assert_and_free_pjrt_error(
                PJRT_RawBuffer_GetOnDeviceSizeInBytes(ptr::addr_of_mut!(gs).cast()),
                3,
            );
            let mut gm = PJRT_RawBuffer_GetMemorySpace_Args {
                struct_size: size_of::<PJRT_RawBuffer_GetMemorySpace_Args>(),
                extension_start: ptr::null_mut(),
                raw_buffer: bad_rb,
                memory_space_out: ptr::null_mut(),
            };
            assert_and_free_pjrt_error(
                PJRT_RawBuffer_GetMemorySpace(ptr::addr_of_mut!(gm).cast()),
                3,
            );
            let mut cp = PJRT_RawBuffer_CopyRaw_Args {
                struct_size: size_of::<PJRT_RawBuffer_CopyRaw_Args>(),
                extension_start: ptr::null_mut(),
                buffer: bad_rb,
                host_ptr: tmp_byte.as_mut_ptr().cast(),
                offset: 0,
                transfer_size: 4,
                event: ptr::null_mut(),
            };
            assert_and_free_pjrt_error(
                PJRT_RawBuffer_CopyRawHostToDevice(ptr::addr_of_mut!(cp).cast()),
                3,
            );
            assert_and_free_pjrt_error(
                PJRT_RawBuffer_CopyRawDeviceToHost(ptr::addr_of_mut!(cp).cast()),
                3,
            );
        }

        for (off, tsz, host_p, exp_code) in [
            (0_i64, 4_i64, ptr::null_mut::<std::ffi::c_void>(), 3_i32),
            (-1_i64, 4_i64, tmp_byte.as_mut_ptr().cast(), 3_i32),
            (0_i64, -1_i64, tmp_byte.as_mut_ptr().cast(), 3_i32),
            (i64::MAX, i64::MAX, tmp_byte.as_mut_ptr().cast(), 3_i32),
            (0_i64, 1024_i64, tmp_byte.as_mut_ptr().cast(), 3_i32),
        ] {
            let mut cp = PJRT_RawBuffer_CopyRaw_Args {
                struct_size: size_of::<PJRT_RawBuffer_CopyRaw_Args>(),
                extension_start: ptr::null_mut(),
                buffer: rb,
                host_ptr: host_p,
                offset: off,
                transfer_size: tsz,
                event: ptr::null_mut(),
            };
            assert_and_free_pjrt_error(
                PJRT_RawBuffer_CopyRawHostToDevice(ptr::addr_of_mut!(cp).cast()),
                exp_code,
            );
            assert_and_free_pjrt_error(
                PJRT_RawBuffer_CopyRawDeviceToHost(ptr::addr_of_mut!(cp).cast()),
                exp_code,
            );
        }
        for copy_fn in [
            PJRT_RawBuffer_CopyRawHostToDevice,
            PJRT_RawBuffer_CopyRawDeviceToHost,
        ] {
            let mut cp0 = PJRT_RawBuffer_CopyRaw_Args {
                struct_size: size_of::<PJRT_RawBuffer_CopyRaw_Args>(),
                extension_start: ptr::null_mut(),
                buffer: rb,
                host_ptr: tmp_byte.as_mut_ptr().cast(),
                offset: 0,
                transfer_size: 0,
                event: ptr::null_mut(),
            };
            assert!(copy_fn(ptr::addr_of_mut!(cp0).cast()).is_null());
            let mut ed0 = PJRT_Event_Destroy_Args {
                struct_size: size_of::<PJRT_Event_Destroy_Args>(),
                extension_start: ptr::null_mut(),
                event: cp0.event,
            };
            assert!(PJRT_Event_Destroy(ptr::addr_of_mut!(ed0).cast()).is_null());
        }
        let mut rb_del = PJRT_RawBuffer_Destroy_Args {
            struct_size: size_of::<PJRT_RawBuffer_Destroy_Args>(),
            extension_start: ptr::null_mut(),
            raw_buffer: rb,
        };
        assert!(PJRT_RawBuffer_Destroy(ptr::addr_of_mut!(rb_del).cast()).is_null());
        let mut state = super::exhaustive_closure_part2_tests::ExhaustiveExtState {
            client,
            b_in,
            b_out,
            b_big,
            ccomp: &mut ccomp,
            exec_ptr,
            tc_v5p: &mut tc_v5p,
        };
        super::exhaustive_closure_part2_tests::verify_megascale_profiler_and_closure(&mut state);
    }
}
