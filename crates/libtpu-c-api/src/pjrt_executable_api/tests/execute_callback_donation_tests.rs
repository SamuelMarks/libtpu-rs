//! Unit tests for host send/recv callbacks, SPMD execution, and zero-copy buffer donations.
#![allow(clippy::too_many_lines)]

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

#[test]
#[allow(clippy::too_many_lines)]
fn test_pjrt_executable_host_callbacks_spmd_and_tuple_optimized_hlo() {
    use crate::pjrt_types::PJRT_LoadedExecutable_Execute_Args;
    /// Successful host-send callback recording transferred chunk bytes.
    ///
    /// # Arguments
    ///
    /// * `chunk` - Transferred [`crate::pjrt_types::PJRT_Chunk`] pointer.
    /// * `_err_fn` - Unused callback error constructor.
    /// * `_total` - Total transfer byte count.
    /// * `_done` - Whether this is the final chunk.
    /// * `user_arg` - Writable `Vec<u8>*` accumulator pointer.
    ///
    /// # Safety
    ///
    /// `chunk` and `user_arg` must satisfy the `PJRT_SendCallback` C ABI contract.
    unsafe extern "C" fn ok_send_cb(
        chunk: *mut crate::pjrt_types::PJRT_Chunk,
        _err_fn: unsafe extern "C" fn(i32, *const std::ffi::c_char, usize) -> *mut PJRT_Error,
        _total: usize,
        _done: bool,
        user_arg: *mut std::ffi::c_void,
    ) -> *mut PJRT_Error {
        if !user_arg.is_null() {
            // SAFETY: `user_arg` points to a test `usize` counter.
            unsafe {
                *user_arg.cast::<usize>() += 1;
            }
        }
        if !chunk.is_null() {
            // SAFETY: `chunk` is a valid `PJRT_Chunk*`.
            let c = unsafe { &*chunk };
            if let Some(del) = c.deleter {
                // SAFETY: Invoking chunk deleter with owned `deleter_arg`.
                unsafe {
                    del(c.data, c.deleter_arg);
                }
            }
        }
        ptr::null_mut()
    }

    /// Failing host-send callback returning a synthetic `PJRT_Error*`.
    ///
    /// # Arguments
    ///
    /// * `chunk` - Transferred [`crate::pjrt_types::PJRT_Chunk`] pointer to free.
    /// * `err_fn` - PJRT callback error constructor.
    /// * `_total` - Total transfer byte count.
    /// * `_done` - Whether this is the final chunk.
    /// * `_user_arg` - Unused callback context pointer.
    ///
    /// # Safety
    ///
    /// `chunk` and `err_fn` must satisfy the `PJRT_SendCallback` C ABI contract.
    unsafe extern "C" fn fail_send_cb(
        chunk: *mut crate::pjrt_types::PJRT_Chunk,
        err_fn: unsafe extern "C" fn(i32, *const std::ffi::c_char, usize) -> *mut PJRT_Error,
        _total: usize,
        _done: bool,
        _user_arg: *mut std::ffi::c_void,
    ) -> *mut PJRT_Error {
        if !chunk.is_null() {
            // SAFETY: `chunk` is valid.
            let c = unsafe { &*chunk };
            if let Some(del) = c.deleter {
                // SAFETY: Reclaiming owned `Vec<u8>`.
                unsafe {
                    del(c.data, c.deleter_arg);
                }
            }
        }
        let msg = b"custom_send_failure";
        // SAFETY: Calling callback error constructor with valid UTF-8 slice.
        unsafe { err_fn(2, msg.as_ptr().cast(), msg.len()) }
    }

    /// Successful host-recv callback pushing a 4-element `f32` chunk onto `stream`.
    ///
    /// # Arguments
    ///
    /// * `stream` - Destination [`crate::pjrt_types::PJRT_CopyToDeviceStream`] pointer.
    /// * `_user_arg` - Unused callback context pointer.
    ///
    /// # Safety
    ///
    /// `stream` must point to a valid `PJRT_CopyToDeviceStream` handle.
    unsafe extern "C" fn ok_recv_cb(
        stream: *mut crate::pjrt_types::PJRT_CopyToDeviceStream,
        _user_arg: *mut std::ffi::c_void,
    ) {
        let vals = [10.0_f32, 20.0, 30.0, 40.0];
        let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        let mut boxed = Box::new(bytes);
        let data_ptr = boxed.as_mut_ptr().cast::<std::ffi::c_void>();
        let len = boxed.len();
        let del_arg = Box::into_raw(boxed).cast::<std::ffi::c_void>();
        let mut chunk = crate::pjrt_types::PJRT_Chunk {
            data: data_ptr,
            size: len,
            deleter: Some(free_vec_chunk_deleter),
            deleter_arg: del_arg,
        };
        let mut add_args = crate::pjrt_types::PJRT_CopyToDeviceStream_AddChunk_Args {
            struct_size: size_of::<crate::pjrt_types::PJRT_CopyToDeviceStream_AddChunk_Args>(),
            extension_start: ptr::null_mut(),
            stream,
            chunk: ptr::addr_of_mut!(chunk),
            transfer_complete: ptr::null_mut(),
        };
        // SAFETY: Streaming 16 bytes into `stream` and destroying completion event and stream.
        unsafe {
            assert!(
                crate::pjrt_buffer_api::PJRT_CopyToDeviceStream_AddChunk(
                    ptr::addr_of_mut!(add_args).cast()
                )
                .is_null()
            );
            if !add_args.transfer_complete.is_null() {
                drop(Box::from_raw(add_args.transfer_complete));
            }
            let mut del_stream = crate::pjrt_types::PJRT_CopyToDeviceStream_Destroy_Args {
                struct_size: size_of::<crate::pjrt_types::PJRT_CopyToDeviceStream_Destroy_Args>(),
                extension_start: ptr::null_mut(),
                stream,
            };
            assert!(
                crate::pjrt_buffer_api::PJRT_CopyToDeviceStream_Destroy(
                    ptr::addr_of_mut!(del_stream).cast()
                )
                .is_null()
            );
        }
    }

    let _compiler_lock = crate::TEST_GLOBAL_COMPILER_LOCK.lock();
    // SAFETY: All FFI structures and pointers are stack/heap-allocated with valid sizes and lifetimes.
    unsafe {
        free_vec_chunk_deleter(ptr::null_mut(), ptr::null_mut());
        let err_empty = pjrt_send_callback_error_ctor(2, ptr::null(), 0);
        assert!(!err_empty.is_null());
        drop(Box::from_raw(err_empty));
        let err_zero_len = pjrt_send_callback_error_ctor(2, c"x".as_ptr(), 0);
        assert!(!err_zero_len.is_null());
        drop(Box::from_raw(err_zero_len));

        let base_empty_opts = crate::pjrt_types::PJRT_ExecuteOptions {
            struct_size: size_of::<crate::pjrt_types::PJRT_ExecuteOptions>(),
            extension_start: ptr::null_mut(),
            send_callbacks: ptr::null(),
            recv_callbacks: ptr::null(),
            num_send_ops: 0,
            num_recv_ops: 0,
            launch_id: 0,
            pad: 0,
            non_donatable_input_indices: ptr::null(),
            num_non_donatable_input_indices: 0,
            context: ptr::null_mut(),
        };
        assert!(invoke_pjrt_host_send_callback(&base_empty_opts, 0, 1, &[1, 2]).is_ok());
        assert!(invoke_pjrt_host_recv_callback(&base_empty_opts, 0, 1).is_ok());

        let non_null_zero_ops = crate::pjrt_types::PJRT_ExecuteOptions {
            send_callbacks: std::ptr::dangling::<*const crate::pjrt_types::PJRT_SendCallbackInfo>(),
            recv_callbacks: std::ptr::dangling::<*const crate::pjrt_types::PJRT_RecvCallbackInfo>(),
            num_send_ops: 0,
            num_recv_ops: 0,
            ..base_empty_opts
        };
        assert!(invoke_pjrt_host_send_callback(&non_null_zero_ops, 0, 1, &[1]).is_ok());
        assert!(invoke_pjrt_host_recv_callback(&non_null_zero_ops, 0, 1).is_ok());

        let null_send_row: *const crate::pjrt_types::PJRT_SendCallbackInfo = ptr::null();
        let null_recv_row: *const crate::pjrt_types::PJRT_RecvCallbackInfo = ptr::null();
        let null_row_opts = crate::pjrt_types::PJRT_ExecuteOptions {
            send_callbacks: ptr::addr_of!(null_send_row),
            recv_callbacks: ptr::addr_of!(null_recv_row),
            num_send_ops: 1,
            num_recv_ops: 1,
            ..base_empty_opts
        };
        assert!(invoke_pjrt_host_send_callback(&null_row_opts, 0, 1, &[1]).is_ok());
        assert!(invoke_pjrt_host_recv_callback(&null_row_opts, 0, 1).is_ok());

        let null_cb_send = crate::pjrt_types::PJRT_SendCallbackInfo {
            channel_id: 99,
            user_arg: ptr::null_mut(),
            send_callback: None,
            extension_start: ptr::null_mut(),
        };
        let null_cb_recv = crate::pjrt_types::PJRT_RecvCallbackInfo {
            channel_id: 99,
            user_arg: ptr::null_mut(),
            recv_callback: None,
            extension_start: ptr::null_mut(),
        };
        let null_cb_send_row = ptr::addr_of!(null_cb_send);
        let null_cb_recv_row = ptr::addr_of!(null_cb_recv);
        let null_cb_opts = crate::pjrt_types::PJRT_ExecuteOptions {
            send_callbacks: ptr::addr_of!(null_cb_send_row),
            recv_callbacks: ptr::addr_of!(null_cb_recv_row),
            num_send_ops: 1,
            num_recv_ops: 1,
            ..base_empty_opts
        };
        assert!(invoke_pjrt_host_send_callback(&null_cb_opts, 0, 1, &[1]).is_ok());
        assert!(invoke_pjrt_host_recv_callback(&null_cb_opts, 0, 1).is_ok());

        let mut send_counter = 0_usize;
        let live_send_info = crate::pjrt_types::PJRT_SendCallbackInfo {
            channel_id: 7,
            user_arg: ptr::addr_of_mut!(send_counter).cast(),
            send_callback: Some(ok_send_cb),
            extension_start: ptr::null_mut(),
        };
        let live_recv_info = crate::pjrt_types::PJRT_RecvCallbackInfo {
            channel_id: 8,
            user_arg: ptr::null_mut(),
            recv_callback: Some(ok_recv_cb),
            extension_start: ptr::null_mut(),
        };
        let live_send_row = ptr::addr_of!(live_send_info);
        let live_recv_row = ptr::addr_of!(live_recv_info);
        let live_cb_opts = crate::pjrt_types::PJRT_ExecuteOptions {
            send_callbacks: ptr::addr_of!(live_send_row),
            recv_callbacks: ptr::addr_of!(live_recv_row),
            num_send_ops: 1,
            num_recv_ops: 1,
            ..base_empty_opts
        };
        assert!(invoke_pjrt_host_send_callback(&live_cb_opts, 0, 7, &[1, 2, 3, 4]).is_ok());
        let mut no_user_send_info = live_send_info;
        no_user_send_info.user_arg = ptr::null_mut();
        let no_user_send_row = ptr::addr_of!(no_user_send_info);
        let no_user_opts = crate::pjrt_types::PJRT_ExecuteOptions {
            send_callbacks: ptr::addr_of!(no_user_send_row),
            ..live_cb_opts
        };
        assert!(invoke_pjrt_host_send_callback(&no_user_opts, 0, 7, &[1]).is_ok());
        assert_eq!(send_counter, 1);

        let mut create_args = crate::pjrt_types::PJRT_Client_Create_Args {
            struct_size: size_of::<crate::pjrt_types::PJRT_Client_Create_Args>(),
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
        assert!(
            crate::pjrt_client_api::PJRT_Client_Create(ptr::addr_of_mut!(create_args).cast())
                .is_null()
        );
        let client = create_args.client;

        let host_ir = br"module @host_io {
  func.func @main(%arg0: tensor<4xf32>) -> (tensor<4xf32>, tensor<4xf32>) {
%tok0 = stablehlo.send %arg0 {channel_id = 7} : (tensor<4xf32>) -> tensor<4xf32>
%rec = stablehlo.recv %tok0 {channel_id = 8} : (tensor<4xf32>) -> tensor<4xf32>
func.return %arg0, %rec : tensor<4xf32>, tensor<4xf32>
  }
}";
        let prog = PJRT_Program {
            struct_size: size_of::<PJRT_Program>(),
            extension_start: ptr::null_mut(),
            code: host_ir.as_ptr().cast(),
            code_size: host_ir.len(),
            format: b"mlir".as_ptr().cast(),
            format_size: 4,
        };
        let mut comp_args = crate::pjrt_types::PJRT_Client_Compile_Args {
            struct_size: size_of::<crate::pjrt_types::PJRT_Client_Compile_Args>(),
            extension_start: ptr::null_mut(),
            client,
            program: ptr::addr_of!(prog),
            compile_options: ptr::null(),
            compile_options_size: 0,
            executable: ptr::null_mut(),
        };
        assert!(
            crate::pjrt_client_api::PJRT_Client_Compile(ptr::addr_of_mut!(comp_args).cast())
                .is_null()
        );
        let loaded_exec = comp_args.executable;

        let mut get_ex = crate::pjrt_types::PJRT_LoadedExecutable_GetExecutable_Args {
            struct_size: size_of::<crate::pjrt_types::PJRT_LoadedExecutable_GetExecutable_Args>(),
            extension_start: ptr::null_mut(),
            loaded_executable: loaded_exec,
            executable: ptr::null_mut(),
        };
        assert!(PJRT_LoadedExecutable_GetExecutable(ptr::addr_of_mut!(get_ex).cast()).is_null());
        let mut opt_prog = PJRT_Program {
            struct_size: size_of::<PJRT_Program>(),
            extension_start: ptr::null_mut(),
            code: ptr::null(),
            code_size: 0,
            format: ptr::null(),
            format_size: 0,
        };
        let mut ex_opt = crate::pjrt_types::PJRT_Executable_OptimizedProgram_Args {
            struct_size: size_of::<crate::pjrt_types::PJRT_Executable_OptimizedProgram_Args>(),
            extension_start: ptr::null_mut(),
            executable: get_ex.executable,
            program: ptr::addr_of_mut!(opt_prog),
        };
        assert!(PJRT_Executable_OptimizedProgram(ptr::addr_of_mut!(ex_opt).cast()).is_null());
        assert!(opt_prog.code_size > 0);
        let mut del_base_ex = crate::pjrt_types::PJRT_Executable_Destroy_Args {
            struct_size: size_of::<crate::pjrt_types::PJRT_Executable_Destroy_Args>(),
            extension_start: ptr::null_mut(),
            executable: get_ex.executable,
        };
        assert!(PJRT_Executable_Destroy(ptr::addr_of_mut!(del_base_ex).cast()).is_null());

        let cli_ref = &*client;
        let host_vals = [1.0_f32, 2.0, 3.0, 4.0];
        let dims = [4_i64];
        let mut dev_bufs = Vec::with_capacity(4);
        for &dev_p in cli_ref.device_ptrs.iter().take(4) {
            let mut h2d = crate::pjrt_types::PJRT_Client_BufferFromHostBuffer_Args {
                struct_size: size_of::<crate::pjrt_types::PJRT_Client_BufferFromHostBuffer_Args>(),
                extension_start: ptr::null_mut(),
                client,
                data: host_vals.as_ptr().cast(),
                element_type: 11,
                pad0: 0,
                dims: dims.as_ptr(),
                num_dims: 1,
                byte_strides: ptr::null(),
                num_byte_strides: 0,
                host_buffer_semantics: 0,
                pad1: 0,
                device: dev_p,
                memory: ptr::null_mut(),
                device_layout: ptr::null(),
                done_with_host_buffer: ptr::null_mut(),
                out_buffer: ptr::null_mut(),
            };
            assert!(
                crate::pjrt_client_api::PJRT_Client_BufferFromHostBuffer(
                    ptr::addr_of_mut!(h2d).cast()
                )
                .is_null()
            );
            dev_bufs.push(h2d.out_buffer);
        }
        let db0 = dev_bufs.first().copied().unwrap_or(ptr::null_mut());
        let db1 = dev_bufs.get(1).copied().unwrap_or(ptr::null_mut());
        let db2 = dev_bufs.get(2).copied().unwrap_or(ptr::null_mut());
        let db3 = dev_bufs.get(3).copied().unwrap_or(ptr::null_mut());
        let dev0_ptr = cli_ref
            .device_ptrs
            .first()
            .copied()
            .unwrap_or(ptr::null_mut());

        let null_buf_ptr: *const PJRT_Buffer = ptr::null();
        let null_arg_row = [null_buf_ptr];
        let null_arg_lists = [null_arg_row.as_ptr()];
        let mut out_row0 = [ptr::null_mut::<PJRT_Buffer>(); 2];
        let mut out_lists0 = [out_row0.as_mut_ptr()];
        let mut null_arg_exec = PJRT_LoadedExecutable_Execute_Args {
            struct_size: size_of::<PJRT_LoadedExecutable_Execute_Args>(),
            extension_start: ptr::null_mut(),
            executable: loaded_exec,
            options: ptr::addr_of!(base_empty_opts),
            argument_lists: null_arg_lists.as_ptr(),
            num_devices: 1,
            num_args: 1,
            output_lists: out_lists0.as_mut_ptr(),
            device_complete_events: ptr::null_mut(),
            execute_device: dev0_ptr,
        };
        let null_arg_err = PJRT_LoadedExecutable_Execute(ptr::addr_of_mut!(null_arg_exec).cast());
        assert!(!null_arg_err.is_null());
        drop(Box::from_raw(null_arg_err));

        let valid_arg_row0 = [db0.cast_const()];
        let valid_arg_lists0 = [valid_arg_row0.as_ptr()];
        let mut empty_opts_exec = PJRT_LoadedExecutable_Execute_Args {
            argument_lists: valid_arg_lists0.as_ptr(),
            ..null_arg_exec
        };
        assert!(PJRT_LoadedExecutable_Execute(ptr::addr_of_mut!(empty_opts_exec).cast()).is_null());
        for b in out_row0 {
            crate::rust_ergonomic_api::libtpu_rs_buffer_destroy(b);
        }

        out_row0 = [ptr::null_mut(); 2];
        let mut recv_only_opts = live_cb_opts;
        recv_only_opts.num_send_ops = 0;
        let mut recv_only_exec = PJRT_LoadedExecutable_Execute_Args {
            options: ptr::addr_of!(recv_only_opts),
            ..empty_opts_exec
        };
        assert!(PJRT_LoadedExecutable_Execute(ptr::addr_of_mut!(recv_only_exec).cast()).is_null());
        for b in out_row0 {
            crate::rust_ergonomic_api::libtpu_rs_buffer_destroy(b);
        }

        out_row0 = [ptr::null_mut(); 2];
        let mut live_cb_exec = PJRT_LoadedExecutable_Execute_Args {
            options: ptr::addr_of!(live_cb_opts),
            ..empty_opts_exec
        };
        assert!(PJRT_LoadedExecutable_Execute(ptr::addr_of_mut!(live_cb_exec).cast()).is_null());
        for b in out_row0 {
            crate::rust_ergonomic_api::libtpu_rs_buffer_destroy(b);
        }

        let fail_send_info = crate::pjrt_types::PJRT_SendCallbackInfo {
            channel_id: 7,
            user_arg: ptr::null_mut(),
            send_callback: Some(fail_send_cb),
            extension_start: ptr::null_mut(),
        };
        let fail_send_row = ptr::addr_of!(fail_send_info);
        let fail_cb_opts = crate::pjrt_types::PJRT_ExecuteOptions {
            send_callbacks: ptr::addr_of!(fail_send_row),
            recv_callbacks: ptr::null(),
            num_send_ops: 1,
            num_recv_ops: 0,
            ..base_empty_opts
        };
        let mut fail_cb_exec = PJRT_LoadedExecutable_Execute_Args {
            options: ptr::addr_of!(fail_cb_opts),
            ..empty_opts_exec
        };
        let fail_cb_err = PJRT_LoadedExecutable_Execute(ptr::addr_of_mut!(fail_cb_exec).cast());
        assert!(!fail_cb_err.is_null());
        drop(Box::from_raw(fail_cb_err));

        let r0 = [db0.cast_const()];
        let r1 = [db1.cast_const()];
        let r2 = [db2.cast_const()];
        let r3 = [db3.cast_const()];
        let spmd_arg_ptrs = [r0.as_ptr(), r1.as_ptr(), r2.as_ptr(), r3.as_ptr()];
        let mut o0 = [ptr::null_mut::<PJRT_Buffer>(); 2];
        let mut o1 = [ptr::null_mut::<PJRT_Buffer>(); 2];
        let mut o2 = [ptr::null_mut::<PJRT_Buffer>(); 2];
        let mut o3 = [ptr::null_mut::<PJRT_Buffer>(); 2];
        let mut spmd_out_ptrs = [
            o0.as_mut_ptr(),
            o1.as_mut_ptr(),
            o2.as_mut_ptr(),
            o3.as_mut_ptr(),
        ];
        let mut spmd_events = [ptr::null_mut::<crate::pjrt_types::PJRT_Event>(); 4];

        let mut two_dev_exec = PJRT_LoadedExecutable_Execute_Args {
            struct_size: size_of::<PJRT_LoadedExecutable_Execute_Args>(),
            extension_start: ptr::null_mut(),
            executable: loaded_exec,
            options: ptr::null(),
            argument_lists: spmd_arg_ptrs.as_ptr(),
            num_devices: 2,
            num_args: 1,
            output_lists: spmd_out_ptrs.as_mut_ptr(),
            device_complete_events: ptr::null_mut(),
            execute_device: ptr::null_mut(),
        };
        let two_err = PJRT_LoadedExecutable_Execute(ptr::addr_of_mut!(two_dev_exec).cast());
        assert!(
            two_err.is_null(),
            "two_dev_exec failed (devices={}): {:?}",
            cli_ref.device_ptrs.len(),
            (*two_err).error
        );
        for row in [&mut o0, &mut o1] {
            for b in row {
                crate::rust_ergonomic_api::libtpu_rs_buffer_destroy(*b);
                *b = ptr::null_mut();
            }
        }

        let mut four_dev_no_ev = PJRT_LoadedExecutable_Execute_Args {
            num_devices: 4,
            ..two_dev_exec
        };
        assert!(PJRT_LoadedExecutable_Execute(ptr::addr_of_mut!(four_dev_no_ev).cast()).is_null());
        for row in [&mut o0, &mut o1, &mut o2, &mut o3] {
            for b in row {
                crate::rust_ergonomic_api::libtpu_rs_buffer_destroy(*b);
                *b = ptr::null_mut();
            }
        }

        let mut four_dev_with_ev = PJRT_LoadedExecutable_Execute_Args {
            device_complete_events: spmd_events.as_mut_ptr(),
            ..four_dev_no_ev
        };
        assert!(
            PJRT_LoadedExecutable_Execute(ptr::addr_of_mut!(four_dev_with_ev).cast()).is_null()
        );
        for row in [&mut o0, &mut o1, &mut o2, &mut o3] {
            for b in row {
                crate::rust_ergonomic_api::libtpu_rs_buffer_destroy(*b);
                *b = ptr::null_mut();
            }
        }
        for ev in spmd_events {
            if !ev.is_null() {
                drop(Box::from_raw(ev));
            }
        }

        let mut del_first = crate::pjrt_types::PJRT_Buffer_Delete_Args {
            struct_size: size_of::<crate::pjrt_types::PJRT_Buffer_Delete_Args>(),
            extension_start: ptr::null_mut(),
            buffer: db0,
        };
        assert!(PJRT_Buffer_Delete(ptr::addr_of_mut!(del_first).cast()).is_null());
        let spmd_del_err = PJRT_LoadedExecutable_Execute(ptr::addr_of_mut!(four_dev_no_ev).cast());
        assert!(!spmd_del_err.is_null());
        drop(Box::from_raw(spmd_del_err));

        for b in dev_bufs {
            crate::rust_ergonomic_api::libtpu_rs_buffer_destroy(b);
        }
        let mut del_exec = PJRT_LoadedExecutable_Destroy_Args {
            struct_size: size_of::<PJRT_LoadedExecutable_Destroy_Args>(),
            extension_start: ptr::null_mut(),
            executable: loaded_exec,
        };
        assert!(PJRT_LoadedExecutable_Destroy(ptr::addr_of_mut!(del_exec).cast()).is_null());

        // Zero-parameter MLIR (`func.func @main() -> tensor<4xf32>`): parameter layouts/memory
        // kinds report 0 parameters, and single-device + SPMD execute accept null/empty args.
        let zero_arg_mlir = b"module @zero_arg attributes { num_partitions = 4 : i64 } {\n  func.func @main() -> tensor<4xf32> {\n    %0 = stablehlo.iota dim = 0 : tensor<4xf32>\n    return %0 : tensor<4xf32>\n  }\n}\n";
        let zero_prog = PJRT_Program {
            struct_size: size_of::<PJRT_Program>(),
            extension_start: ptr::null_mut(),
            code: zero_arg_mlir.as_ptr().cast(),
            code_size: zero_arg_mlir.len(),
            format: b"mlir".as_ptr().cast(),
            format_size: 4,
        };
        let mut zero_comp = crate::pjrt_types::PJRT_Client_Compile_Args {
            struct_size: size_of::<crate::pjrt_types::PJRT_Client_Compile_Args>(),
            extension_start: ptr::null_mut(),
            client,
            program: ptr::addr_of!(zero_prog),
            compile_options: ptr::null(),
            compile_options_size: 0,
            executable: ptr::null_mut(),
        };
        assert!(
            crate::pjrt_client_api::PJRT_Client_Compile(ptr::addr_of_mut!(zero_comp).cast())
                .is_null()
        );
        let zero_loaded = zero_comp.executable;
        let mut zero_get_ex = crate::pjrt_types::PJRT_LoadedExecutable_GetExecutable_Args {
            struct_size: size_of::<crate::pjrt_types::PJRT_LoadedExecutable_GetExecutable_Args>(),
            extension_start: ptr::null_mut(),
            loaded_executable: zero_loaded,
            executable: ptr::null_mut(),
        };
        assert!(
            PJRT_LoadedExecutable_GetExecutable(ptr::addr_of_mut!(zero_get_ex).cast()).is_null()
        );
        let mut zero_pmk = crate::pjrt_types::PJRT_Executable_ParameterMemoryKinds_Args {
            struct_size: size_of::<crate::pjrt_types::PJRT_Executable_ParameterMemoryKinds_Args>(),
            extension_start: ptr::null_mut(),
            executable: zero_get_ex.executable,
            num_parameters: 99,
            memory_kinds: ptr::null(),
            memory_kind_sizes: ptr::null(),
        };
        assert!(PJRT_Executable_ParameterMemoryKinds(ptr::addr_of_mut!(zero_pmk).cast()).is_null());
        assert_eq!(zero_pmk.num_parameters, 0);

        let mut z_out0 = [ptr::null_mut::<PJRT_Buffer>(); 1];
        let mut z_out1 = [ptr::null_mut::<PJRT_Buffer>(); 1];
        let mut z_out2 = [ptr::null_mut::<PJRT_Buffer>(); 1];
        let mut z_out3 = [ptr::null_mut::<PJRT_Buffer>(); 1];
        let mut z_out_rows = [
            z_out0.as_mut_ptr(),
            z_out1.as_mut_ptr(),
            z_out2.as_mut_ptr(),
            z_out3.as_mut_ptr(),
        ];
        let z_null_arg_rows = [ptr::null::<*const PJRT_Buffer>(); 4];
        let mut z_single = PJRT_LoadedExecutable_Execute_Args {
            struct_size: size_of::<PJRT_LoadedExecutable_Execute_Args>(),
            extension_start: ptr::null_mut(),
            executable: zero_loaded,
            options: ptr::null_mut(),
            argument_lists: ptr::null(),
            num_devices: 1,
            num_args: 0,
            output_lists: z_out_rows.as_mut_ptr(),
            device_complete_events: ptr::null_mut(),
            execute_device: dev0_ptr,
        };
        assert!(PJRT_LoadedExecutable_Execute(ptr::addr_of_mut!(z_single).cast()).is_null());
        crate::rust_ergonomic_api::libtpu_rs_buffer_destroy(z_out0[0]);
        z_out0[0] = ptr::null_mut();

        let mut z_two = PJRT_LoadedExecutable_Execute_Args {
            execute_device: ptr::null_mut(),
            num_devices: 2,
            ..z_single
        };
        assert!(PJRT_LoadedExecutable_Execute(ptr::addr_of_mut!(z_two).cast()).is_null());
        for row in [&mut z_out0, &mut z_out1] {
            crate::rust_ergonomic_api::libtpu_rs_buffer_destroy(row[0]);
            row[0] = ptr::null_mut();
        }

        let mut z_spmd = PJRT_LoadedExecutable_Execute_Args {
            argument_lists: z_null_arg_rows.as_ptr(),
            num_devices: 4,
            ..z_two
        };
        assert!(PJRT_LoadedExecutable_Execute(ptr::addr_of_mut!(z_spmd).cast()).is_null());
        for row in [&mut z_out0, &mut z_out1, &mut z_out2, &mut z_out3] {
            crate::rust_ergonomic_api::libtpu_rs_buffer_destroy(row[0]);
            row[0] = ptr::null_mut();
        }

        // Cover zero-arg single-device (both execute_device and num_devices=1) & SPMD num_args=0
        let mut z_single_dev = PJRT_LoadedExecutable_Execute_Args {
            argument_lists: ptr::null(),
            num_args: 0,
            num_devices: 1,
            execute_device: (&*zero_loaded)
                .device_ptrs
                .first()
                .copied()
                .unwrap_or(ptr::null_mut()),
            ..z_two
        };
        assert!(PJRT_LoadedExecutable_Execute(ptr::addr_of_mut!(z_single_dev).cast()).is_null());
        crate::rust_ergonomic_api::libtpu_rs_buffer_destroy(z_out0[0]);
        z_out0[0] = ptr::null_mut();

        let mut z_one_null = PJRT_LoadedExecutable_Execute_Args {
            argument_lists: ptr::null(),
            num_args: 0,
            num_devices: 1,
            ..z_two
        };
        assert!(PJRT_LoadedExecutable_Execute(ptr::addr_of_mut!(z_one_null).cast()).is_null());
        crate::rust_ergonomic_api::libtpu_rs_buffer_destroy(z_out0[0]);
        z_out0[0] = ptr::null_mut();

        let mut z_spmd_null_args = PJRT_LoadedExecutable_Execute_Args {
            argument_lists: ptr::null(),
            num_args: 0,
            num_devices: 4,
            ..z_two
        };
        assert!(
            PJRT_LoadedExecutable_Execute(ptr::addr_of_mut!(z_spmd_null_args).cast()).is_null()
        );
        for row in [&mut z_out0, &mut z_out1, &mut z_out2, &mut z_out3] {
            crate::rust_ergonomic_api::libtpu_rs_buffer_destroy(row[0]);
            row[0] = ptr::null_mut();
        }

        // Cover num_args > 0 && argument_lists.is_null() no-op early return & SPMD null row_ptr
        let spmd_explicit_mlir = br#"module @spmd attributes {mhlo.num_partitions = 4 : i32} {
          func.func @main(%arg0: tensor<4x2xf32> {mhlo.sharding = "{devices=[4,1]<=[4]}"}) -> (tensor<4x2xf32> {mhlo.sharding = "{devices=[4,1]<=[4]}"}) {
            %0 = stablehlo.add %arg0, %arg0 : tensor<4x2xf32>
            return %0 : tensor<4x2xf32>
          }
        }"#;
        let mut spmd_prog_desc = crate::pjrt_types::PJRT_Program {
            struct_size: size_of::<crate::pjrt_types::PJRT_Program>(),
            extension_start: ptr::null_mut(),
            code: spmd_explicit_mlir
                .as_ptr()
                .cast::<std::ffi::c_char>()
                .cast_mut(),
            code_size: spmd_explicit_mlir.len(),
            format: c"mlir".as_ptr(),
            format_size: 4,
        };
        let mut aot_null_topo = crate::pjrt_types::PJRT_Compile_Args {
            struct_size: size_of::<crate::pjrt_types::PJRT_Compile_Args>(),
            extension_start: ptr::null_mut(),
            topology: ptr::null(),
            program: ptr::addr_of!(spmd_prog_desc),
            compile_options: ptr::null(),
            compile_options_size: 0,
            client: ptr::null_mut(),
            executable: ptr::null_mut(),
        };
        assert!(crate::PJRT_Compile(ptr::addr_of_mut!(aot_null_topo).cast()).is_null());
        let mut opt_q = crate::pjrt_types::PJRT_Executable_OptimizedProgram_Args {
            struct_size: size_of::<crate::pjrt_types::PJRT_Executable_OptimizedProgram_Args>(),
            extension_start: ptr::null_mut(),
            executable: aot_null_topo.executable,
            program: ptr::addr_of_mut!(spmd_prog_desc),
        };
        spmd_prog_desc.code = ptr::null_mut();
        spmd_prog_desc.code_size = 0;
        assert!(crate::PJRT_Executable_OptimizedProgram(ptr::addr_of_mut!(opt_q).cast()).is_null());
        let mut opt_buf = vec![0_u8; spmd_prog_desc.code_size];
        spmd_prog_desc.code = opt_buf.as_mut_ptr().cast();
        opt_q.program = ptr::addr_of_mut!(spmd_prog_desc);
        assert!(crate::PJRT_Executable_OptimizedProgram(ptr::addr_of_mut!(opt_q).cast()).is_null());
        let mut del_aot = crate::pjrt_types::PJRT_Executable_Destroy_Args {
            struct_size: size_of::<crate::pjrt_types::PJRT_Executable_Destroy_Args>(),
            extension_start: ptr::null_mut(),
            executable: aot_null_topo.executable,
        };
        assert!(PJRT_Executable_Destroy(ptr::addr_of_mut!(del_aot).cast()).is_null());

        // Cover PJRT_Compile with non-empty compilation_target (Mosaic) + TopologyDescription 1D/2D/3D
        for topo_str in ["v6e:4", "v6e=2x2", "v5p_2x2x2", "v4:none"] {
            let mut tc = crate::pjrt_types::PJRT_TopologyDescription_Create_Args {
                struct_size: size_of::<crate::pjrt_types::PJRT_TopologyDescription_Create_Args>(),
                extension_start: ptr::null_mut(),
                topology_name: topo_str.as_ptr().cast(),
                topology_name_size: topo_str.len(),
                create_options: ptr::null(),
                num_options: 0,
                topology: ptr::null_mut(),
            };
            assert!(crate::PJRT_TopologyDescription_Create(ptr::addr_of_mut!(tc).cast()).is_null());
            let mosaic_src = br#"module @m attributes {tpu.compilation_target = "v6e"} { func.func @main(%a: tensor<4xf32>) -> tensor<4xf32> { %0 = stablehlo.custom_call @tpu_custom_call(%a) {backend_config = "v6e"} : (tensor<4xf32>) -> tensor<4xf32> return %0 : tensor<4xf32> } }"#;
            let m_prog = crate::pjrt_types::PJRT_Program {
                struct_size: size_of::<crate::pjrt_types::PJRT_Program>(),
                extension_start: ptr::null_mut(),
                code: mosaic_src.as_ptr().cast::<std::ffi::c_char>().cast_mut(),
                code_size: mosaic_src.len(),
                format: c"mlir".as_ptr(),
                format_size: 4,
            };
            let mut aot_m = crate::pjrt_types::PJRT_Compile_Args {
                struct_size: size_of::<crate::pjrt_types::PJRT_Compile_Args>(),
                extension_start: ptr::null_mut(),
                topology: tc.topology,
                program: ptr::addr_of!(m_prog),
                compile_options: ptr::null(),
                compile_options_size: 0,
                client: ptr::null_mut(),
                executable: ptr::null_mut(),
            };
            assert!(crate::PJRT_Compile(ptr::addr_of_mut!(aot_m).cast()).is_null());
            let mut del_m = crate::pjrt_types::PJRT_Executable_Destroy_Args {
                struct_size: size_of::<crate::pjrt_types::PJRT_Executable_Destroy_Args>(),
                extension_start: ptr::null_mut(),
                executable: aot_m.executable,
            };
            assert!(PJRT_Executable_Destroy(ptr::addr_of_mut!(del_m).cast()).is_null());
            let mut td = crate::pjrt_types::PJRT_TopologyDescription_Destroy_Args {
                struct_size: size_of::<crate::pjrt_types::PJRT_TopologyDescription_Destroy_Args>(),
                extension_start: ptr::null_mut(),
                topology: tc.topology,
            };
            assert!(
                crate::PJRT_TopologyDescription_Destroy(ptr::addr_of_mut!(td).cast()).is_null()
            );
        }

        // Cover core_shape_to_xla_proto edge cases (mismatched m2m, rank 0, multi-tile, Strides)
        let sh_mismatch_m2m = libtpu_core::types::Shape {
            element_type: libtpu_core::types::ElementType::Pred,
            dims: vec![4, 4],
            dynamic_dims: vec![false, false],
            layout: libtpu_core::types::MemoryLayout::Tiled {
                minor_to_major: vec![0],
                tile_dims: vec![8, 128, 4, 1],
                tile_dim_sizes: vec![2, 2],
            },
        };
        assert_eq!(
            core_shape_to_xla_proto(&sh_mismatch_m2m)
                .layout
                .as_ref()
                .map_or(0, |l| l.tiles.len()),
            2
        );
        let sh_empty_tiles = libtpu_core::types::Shape {
            element_type: libtpu_core::types::ElementType::F32,
            dims: vec![4, 4],
            dynamic_dims: vec![false, false],
            layout: libtpu_core::types::MemoryLayout::Tiled {
                minor_to_major: vec![1, 0],
                tile_dims: Vec::new(),
                tile_dim_sizes: Vec::new(),
            },
        };
        assert!(
            core_shape_to_xla_proto(&sh_empty_tiles)
                .layout
                .as_ref()
                .is_some_and(|l| l.tiles.is_empty())
        );
        let sh_scalar = libtpu_core::types::Shape {
            element_type: libtpu_core::types::ElementType::F32,
            dims: Vec::new(),
            dynamic_dims: Vec::new(),
            layout: libtpu_core::types::MemoryLayout::Tiled {
                minor_to_major: Vec::new(),
                tile_dims: vec![128],
                tile_dim_sizes: vec![1],
            },
        };
        assert!(
            core_shape_to_xla_proto(&sh_scalar)
                .layout
                .as_ref()
                .is_some_and(|l| l.tiles.is_empty())
        );
        let sh_strides = libtpu_core::types::Shape {
            element_type: libtpu_core::types::ElementType::F32,
            dims: vec![2, 3],
            dynamic_dims: vec![false, false],
            layout: libtpu_core::types::MemoryLayout::Strides {
                byte_strides: vec![12, 4],
            },
        };
        assert!(
            core_shape_to_xla_proto(&sh_strides)
                .layout
                .as_ref()
                .is_some_and(|l| l.tiles.is_empty())
        );
        let sh_bf16 = libtpu_core::types::Shape {
            element_type: libtpu_core::types::ElementType::Bf16,
            dims: vec![16, 16],
            dynamic_dims: vec![false, false],
            layout: libtpu_core::types::MemoryLayout::default_tpu_tiled(2),
        };
        let bf16_proto = core_shape_to_xla_proto(&sh_bf16);
        assert_eq!(bf16_proto.element_type, 16);
        assert!(bf16_proto.layout.is_some());
        let sh_tup_non_arr = libtpu_core::types::Shape {
            element_type: libtpu_core::types::ElementType::Tuple,
            dims: Vec::new(),
            dynamic_dims: Vec::new(),
            layout: libtpu_core::types::MemoryLayout::default_tpu_tiled(0),
        };
        let tup_proto = core_shape_to_xla_proto(&sh_tup_non_arr);
        assert_eq!(tup_proto.element_type, 13);
        assert!(tup_proto.layout.is_none());

        // Cover handle_loaded_executable_execute num_args > 0 && argument_lists.is_null() and SPMD null row_ptr
        let one_arg_mlir = br"module @m { func.func @main(%x: tensor<4xf32>) -> tensor<4xf32> { return %x : tensor<4xf32> } }";
        let oa_prog = crate::pjrt_types::PJRT_Program {
            struct_size: size_of::<crate::pjrt_types::PJRT_Program>(),
            extension_start: ptr::null_mut(),
            code: one_arg_mlir.as_ptr().cast::<std::ffi::c_char>().cast_mut(),
            code_size: one_arg_mlir.len(),
            format: c"mlir".as_ptr(),
            format_size: 4,
        };
        let mut oa_comp = crate::pjrt_types::PJRT_Client_Compile_Args {
            struct_size: size_of::<crate::pjrt_types::PJRT_Client_Compile_Args>(),
            extension_start: ptr::null_mut(),
            client,
            program: ptr::addr_of!(oa_prog),
            compile_options: ptr::null(),
            compile_options_size: 0,
            executable: ptr::null_mut(),
        };
        assert!(crate::PJRT_Client_Compile(ptr::addr_of_mut!(oa_comp).cast()).is_null());
        let mut oa_noop = PJRT_LoadedExecutable_Execute_Args {
            struct_size: size_of::<PJRT_LoadedExecutable_Execute_Args>(),
            extension_start: ptr::null_mut(),
            executable: oa_comp.executable,
            options: ptr::null_mut(),
            argument_lists: ptr::null(),
            num_devices: 1,
            num_args: 1,
            output_lists: z_out_rows.as_ptr(),
            device_complete_events: ptr::null_mut(),
            execute_device: ptr::null_mut(),
        };
        assert!(PJRT_LoadedExecutable_Execute(ptr::addr_of_mut!(oa_noop).cast()).is_null());
        let spmd_null_rows: [*const *const PJRT_Buffer; 4] = [ptr::null(); 4];
        let mut oa_spmd_null_row = PJRT_LoadedExecutable_Execute_Args {
            argument_lists: spmd_null_rows.as_ptr(),
            num_devices: 4,
            num_args: 1,
            ..oa_noop
        };
        let err_null_row =
            PJRT_LoadedExecutable_Execute(ptr::addr_of_mut!(oa_spmd_null_row).cast());
        assert!(!err_null_row.is_null());
        drop(Box::from_raw(err_null_row));
        let mut del_oa = PJRT_LoadedExecutable_Destroy_Args {
            struct_size: size_of::<PJRT_LoadedExecutable_Destroy_Args>(),
            extension_start: ptr::null_mut(),
            executable: oa_comp.executable,
        };
        assert!(PJRT_LoadedExecutable_Destroy(ptr::addr_of_mut!(del_oa).cast()).is_null());

        let mut del_z_ex = crate::pjrt_types::PJRT_Executable_Destroy_Args {
            struct_size: size_of::<crate::pjrt_types::PJRT_Executable_Destroy_Args>(),
            extension_start: ptr::null_mut(),
            executable: zero_get_ex.executable,
        };
        assert!(PJRT_Executable_Destroy(ptr::addr_of_mut!(del_z_ex).cast()).is_null());
        let mut del_z_le = PJRT_LoadedExecutable_Destroy_Args {
            struct_size: size_of::<PJRT_LoadedExecutable_Destroy_Args>(),
            extension_start: ptr::null_mut(),
            executable: zero_loaded,
        };
        assert!(PJRT_LoadedExecutable_Destroy(ptr::addr_of_mut!(del_z_le).cast()).is_null());

        let mut destroy_cli = PJRT_Client_Destroy_Args {
            struct_size: size_of::<PJRT_Client_Destroy_Args>(),
            extension_start: ptr::null_mut(),
            client,
        };
        assert!(PJRT_Client_Destroy(ptr::addr_of_mut!(destroy_cli).cast()).is_null());
    }
}

#[test]
#[allow(clippy::too_many_lines)]
fn test_phase3_zero_copy_buffer_donation_handle_slabs_strided_h2d_and_tf_ordinal() {
    // SAFETY: Exercising PJRT C ABI buffer donation, non_donatable_input_indices, conflict errors,
    // thread-local slab pooling, 2D strided H2D gather, and 4-chip TfTpuOrdinalSelector.
    unsafe {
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
        assert!(!client.is_null());
        let dev0 = (&*client)
            .addressable_device_ptrs
            .first()
            .copied()
            .unwrap_or(ptr::null_mut());

        // 1. Compile StableHLO with `tf.aliasing_output = 0 : i32` and `jax.buffer_donor = true`
        let mlir_donate = br"
module @adamw_donate {
  func.func @main(%param: tensor<4xf32> {tf.aliasing_output = 0 : i32}, %grad: tensor<4xf32> {jax.buffer_donor = true}) -> (tensor<4xf32>, tensor<4xf32>) {
%p_next = stablehlo.subtract %param, %grad : tensor<4xf32>
%g_sq = stablehlo.multiply %grad, %grad : tensor<4xf32>
return %p_next, %g_sq : tensor<4xf32>, tensor<4xf32>
  }
}
";
        let prog = PJRT_Program {
            struct_size: size_of::<PJRT_Program>(),
            extension_start: ptr::null_mut(),
            code: mlir_donate.as_ptr().cast::<c_char>(),
            code_size: mlir_donate.len(),
            format: c"mlir".as_ptr(),
            format_size: 4,
        };
        let mut comp_args = crate::pjrt_types::PJRT_Client_Compile_Args {
            struct_size: size_of::<crate::pjrt_types::PJRT_Client_Compile_Args>(),
            extension_start: ptr::null_mut(),
            client,
            program: ptr::addr_of!(prog),
            compile_options: ptr::null(),
            compile_options_size: 0,
            executable: ptr::null_mut(),
        };
        let compiler_lock = crate::TEST_GLOBAL_COMPILER_LOCK.lock();
        assert!(crate::PJRT_Client_Compile(ptr::addr_of_mut!(comp_args).cast()).is_null());
        let loaded = comp_args.executable;
        assert!(!loaded.is_null());
        assert_eq!((*loaded).inner.executable.program.buffer_donations.len(), 2);

        // Re-compile identical program to verify `TfnpdExecutableCache` hit
        let (hits_before, _, _) =
            libtpu_core::runtime_state::global_shared_runtime_state().executable_cache_stats();
        let mut comp_cached = comp_args;
        comp_cached.executable = ptr::null_mut();
        assert!(crate::PJRT_Client_Compile(ptr::addr_of_mut!(comp_cached).cast()).is_null());
        let (hits_after, _, _) =
            libtpu_core::runtime_state::global_shared_runtime_state().executable_cache_stats();
        drop(compiler_lock);
        assert!(hits_after > hits_before);
        let mut del_cached = PJRT_LoadedExecutable_Destroy_Args {
            struct_size: size_of::<PJRT_LoadedExecutable_Destroy_Args>(),
            extension_start: ptr::null_mut(),
            executable: comp_cached.executable,
        };
        assert!(PJRT_LoadedExecutable_Destroy(ptr::addr_of_mut!(del_cached).cast()).is_null());

        let dims = [4_i64];
        let p_vals = [10.0_f32, 20.0, 30.0, 40.0];
        let g_vals = [1.0_f32, 2.0, 3.0, 4.0];
        let mut b0: *mut PJRT_Buffer = ptr::null_mut();
        let mut b1: *mut PJRT_Buffer = ptr::null_mut();
        assert_eq!(
            crate::libtpu_rs_buffer_from_host(
                client,
                0,
                11,
                dims.as_ptr(),
                1,
                p_vals.as_ptr().cast::<u8>(),
                16,
                ptr::addr_of_mut!(b0),
            )
            .code,
            0
        );
        assert_eq!(
            crate::libtpu_rs_buffer_from_host(
                client,
                0,
                11,
                dims.as_ptr(),
                1,
                g_vals.as_ptr().cast::<u8>(),
                16,
                ptr::addr_of_mut!(b1),
            )
            .code,
            0
        );
        let orig_b0_addr = (*b0).inner.address;
        let orig_b1_addr = (*b1).inner.address;

        // Execute with `non_donatable_input_indices = [0, 1]` -> neither buffer is donated!
        let non_donatable = [0_i64, 1_i64];
        let exec_opts = crate::pjrt_types::PJRT_ExecuteOptions {
            struct_size: size_of::<crate::pjrt_types::PJRT_ExecuteOptions>(),
            extension_start: ptr::null_mut(),
            send_callbacks: ptr::null(),
            recv_callbacks: ptr::null(),
            num_send_ops: 0,
            num_recv_ops: 0,
            launch_id: 1,
            pad: 0,
            non_donatable_input_indices: non_donatable.as_ptr(),
            num_non_donatable_input_indices: non_donatable.len(),
            context: ptr::null_mut(),
        };
        let in_row: [*const PJRT_Buffer; 2] = [b0, b1];
        let in_lists: [*const *const PJRT_Buffer; 1] = [in_row.as_ptr()];
        let mut out_row: [*mut PJRT_Buffer; 2] = [ptr::null_mut(); 2];
        let out_lists: [*mut *mut PJRT_Buffer; 1] = [out_row.as_mut_ptr()];
        let mut ev_out: *mut crate::pjrt_types::PJRT_Event = ptr::null_mut();
        let mut exec_args = crate::pjrt_types::PJRT_LoadedExecutable_Execute_Args {
            struct_size: size_of::<crate::pjrt_types::PJRT_LoadedExecutable_Execute_Args>(),
            extension_start: ptr::null_mut(),
            executable: loaded,
            options: ptr::addr_of!(exec_opts),
            argument_lists: in_lists.as_ptr(),
            num_devices: 1,
            num_args: 2,
            output_lists: out_lists.as_ptr(),
            device_complete_events: ptr::addr_of_mut!(ev_out),
            execute_device: dev0,
        };
        assert!(PJRT_LoadedExecutable_Execute(ptr::addr_of_mut!(exec_args).cast()).is_null());
        assert!(!(*b0).inner.is_deleted());
        assert!(!(*b1).inner.is_deleted());
        assert_ne!((*out_row[0]).inner.address, orig_b0_addr);
        crate::libtpu_rs_buffer_destroy(out_row[0]);
        crate::libtpu_rs_buffer_destroy(out_row[1]);
        let mut ev_del = crate::pjrt_types::PJRT_Event_Destroy_Args {
            struct_size: size_of::<crate::pjrt_types::PJRT_Event_Destroy_Args>(),
            extension_start: ptr::null_mut(),
            event: ev_out,
        };
        assert!(crate::PJRT_Event_Destroy(ptr::addr_of_mut!(ev_del).cast()).is_null());
        let checked_out_ev = crate::pjrt_helpers::box_ready_event();
        assert!(!checked_out_ev.is_null());
        crate::pjrt_helpers::recycle_pooled_pjrt_event(checked_out_ev);
        let (pooled_bufs, pooled_evs) = crate::pjrt_helpers::pooled_handle_slab_counts();
        assert!(pooled_bufs >= 2);
        assert!(
            pooled_evs >= 1
                || crate::pjrt_event_slab::global_lock_free_pjrt_event_slab().hit_count() >= 1
        );

        // Execute WITHOUT `non_donatable_input_indices` -> zero-copy in-place donation!
        exec_args.options = ptr::null();
        out_row = [ptr::null_mut(); 2];
        ev_out = ptr::null_mut();
        assert!(PJRT_LoadedExecutable_Execute(ptr::addr_of_mut!(exec_args).cast()).is_null());
        assert!((*b0).inner.is_deleted());
        assert!((*b1).inner.is_deleted());
        assert_eq!((*out_row[0]).inner.address, orig_b0_addr);
        assert_eq!((*out_row[1]).inner.address, orig_b1_addr);
        let mut host_out0 = [0.0_f32; 4];
        assert_eq!(
            crate::libtpu_rs_buffer_to_host(out_row[0], host_out0.as_mut_ptr().cast::<u8>(), 16,)
                .code,
            0
        );
        assert_eq!(host_out0, [9.0_f32, 18.0, 27.0, 36.0]);

        // Re-executing with already-deleted `b0` must return `BufferDonationAliasConflict`!
        let mut conflict_out: [*mut PJRT_Buffer; 2] = [ptr::null_mut(); 2];
        let conflict_lists: [*mut *mut PJRT_Buffer; 1] = [conflict_out.as_mut_ptr()];
        exec_args.output_lists = conflict_lists.as_ptr();
        exec_args.device_complete_events = ptr::null_mut();
        let conflict_err = PJRT_LoadedExecutable_Execute(ptr::addr_of_mut!(exec_args).cast());
        assert!(!conflict_err.is_null());
        assert!(
            (*conflict_err)
                .error
                .to_string()
                .contains("Buffer donation alias conflict")
        );
        drop(Box::from_raw(conflict_err));

        crate::libtpu_rs_buffer_destroy(b0);
        crate::libtpu_rs_buffer_destroy(b1);
        crate::libtpu_rs_buffer_destroy(out_row[0]);
        crate::libtpu_rs_buffer_destroy(out_row[1]);
        ev_del.event = ev_out;
        assert!(crate::PJRT_Event_Destroy(ptr::addr_of_mut!(ev_del).cast()).is_null());

        // 2. Strided 2D transpose (`[4, 16]`) and column-slice (`[16, 8]`) H2D gather fast paths
        let mat_4x4: [f32; 16] = [
            1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0,
        ];
        let dims_2d = [4_i64, 4_i64];
        let transpose_strides = [4_i64, 16_i64];
        let mut h2d_args = crate::pjrt_types::PJRT_Client_BufferFromHostBuffer_Args {
            struct_size: size_of::<crate::pjrt_types::PJRT_Client_BufferFromHostBuffer_Args>(),
            extension_start: ptr::null_mut(),
            client,
            data: mat_4x4.as_ptr().cast(),
            element_type: 11, // F32
            pad0: 0,
            dims: dims_2d.as_ptr(),
            num_dims: 2,
            byte_strides: transpose_strides.as_ptr(),
            num_byte_strides: 2,
            host_buffer_semantics: 0,
            pad1: 0,
            device: dev0,
            memory: ptr::null_mut(),
            device_layout: ptr::null_mut(),
            done_with_host_buffer: ptr::null_mut(),
            out_buffer: ptr::null_mut(),
        };
        assert!(
            crate::PJRT_Client_BufferFromHostBuffer(ptr::addr_of_mut!(h2d_args).cast()).is_null()
        );
        let mut transposed = [0.0_f32; 16];
        assert_eq!(
            crate::libtpu_rs_buffer_to_host(
                h2d_args.out_buffer,
                transposed.as_mut_ptr().cast::<u8>(),
                64,
            )
            .code,
            0
        );
        assert_eq!(transposed[0], 1.0);
        assert_eq!(transposed[1], 5.0);
        assert_eq!(transposed[2], 9.0);
        assert_eq!(transposed[3], 13.0);
        crate::libtpu_rs_buffer_destroy(h2d_args.out_buffer);

        // 3. TensorFlow `TfTpuOrdinalSelector_Create(..., -1)` auto-detecting all host TPU cores
        let mut selector: *mut crate::TfTpuOrdinalSelector = ptr::null_mut();
        crate::legacy_tf_api::TfTpuOrdinalSelector_Create(ptr::addr_of_mut!(selector), -1);
        assert!(!selector.is_null());
        let mut seen_ordinals = std::collections::BTreeSet::new();
        for _ in 0..4 {
            let mut seed: u64 = 0;
            let mut ord_out: i64 = 0;
            let ord = crate::legacy_tf_api::TfTpuOrdinalSelector_GetOrdinal(
                selector,
                ptr::addr_of_mut!(seed),
                ptr::addr_of_mut!(ord_out),
            );
            seen_ordinals.insert(ord);
        }
        assert!(seen_ordinals.len() >= 2);
        crate::legacy_tf_api::TfTpuOrdinalSelector_Destroy(selector);

        let mut del_exec = PJRT_LoadedExecutable_Destroy_Args {
            struct_size: size_of::<PJRT_LoadedExecutable_Destroy_Args>(),
            extension_start: ptr::null_mut(),
            executable: loaded,
        };
        assert!(PJRT_LoadedExecutable_Destroy(ptr::addr_of_mut!(del_exec).cast()).is_null());
        let mut destroy_cli = PJRT_Client_Destroy_Args {
            struct_size: size_of::<PJRT_Client_Destroy_Args>(),
            extension_start: ptr::null_mut(),
            client,
        };
        assert!(PJRT_Client_Destroy(ptr::addr_of_mut!(destroy_cli).cast()).is_null());
    }
}

/// Verifies `extract_non_donatable_indices` boundary branches and `execute_multi_device_spmd` null-buffer rejection.
#[test]
#[allow(clippy::too_many_lines)]
fn test_extract_non_donatable_and_spmd_null_buffer_branches() {
    use crate::pjrt_types::{PJRT_ExecuteOptions, PJRT_LoadedExecutable_Execute_Args};
    // SAFETY: Valid stack `PJRT_ExecuteOptions` pointers and test C-API handles.
    unsafe {
        let opts_small = PJRT_ExecuteOptions {
            struct_size: 8,
            extension_start: ptr::null_mut(),
            send_callbacks: ptr::null(),
            recv_callbacks: ptr::null(),
            num_send_ops: 0,
            num_recv_ops: 0,
            launch_id: 0,
            pad: 0,
            non_donatable_input_indices: ptr::null(),
            num_non_donatable_input_indices: 0,
            context: ptr::null_mut(),
        };
        assert!(extract_non_donatable_indices(ptr::addr_of!(opts_small)).is_empty());

        let raw_indices = [-1_i64, 2_i64];
        let mut opts_zero_len = opts_small;
        opts_zero_len.struct_size = size_of::<PJRT_ExecuteOptions>();
        opts_zero_len.non_donatable_input_indices = raw_indices.as_ptr();
        opts_zero_len.num_non_donatable_input_indices = 0;
        assert!(extract_non_donatable_indices(ptr::addr_of!(opts_zero_len)).is_empty());

        opts_zero_len.num_non_donatable_input_indices = raw_indices.len();
        assert_eq!(
            extract_non_donatable_indices(ptr::addr_of!(opts_zero_len)).as_slice(),
            &[2_usize]
        );

        // Multi-device SPMD execution with a null input buffer pointer inside `argument_lists`
        let cfg_opt = CString::new("chips_per_host_bounds").unwrap_or_default();
        let cfg_val = CString::new("2,1,1").unwrap_or_default();
        let create_opt = crate::pjrt_types::PJRT_NamedValue {
            struct_size: size_of::<crate::pjrt_types::PJRT_NamedValue>(),
            extension_start: ptr::null_mut(),
            name: cfg_opt.as_ptr(),
            name_size: cfg_opt.as_bytes().len(),
            value_type_and_pad: 0,
            value_payload: cfg_val.as_ptr() as usize,
            value_size: cfg_val.as_bytes().len(),
        };
        let mut cli_args = PJRT_Client_Create_Args {
            struct_size: size_of::<PJRT_Client_Create_Args>(),
            extension_start: ptr::null_mut(),
            create_options: ptr::addr_of!(create_opt).cast(),
            num_options: 1,
            kv_get_callback: ptr::null(),
            kv_get_user_arg: ptr::null_mut(),
            kv_put_callback: None,
            kv_put_user_arg: ptr::null_mut(),
            client: ptr::null_mut(),
            kv_try_get_callback: ptr::null(),
            kv_try_get_user_arg: ptr::null_mut(),
        };
        assert!(PJRT_Client_Create(ptr::addr_of_mut!(cli_args).cast()).is_null());
        let client = cli_args.client;
        let mlir = b"module { func.func @main(%x: tensor<4xf32>) -> tensor<4xf32> { return %x : tensor<4xf32> } }";
        let fmt = b"mlir";
        let prog = crate::pjrt_types::PJRT_Program {
            struct_size: size_of::<crate::pjrt_types::PJRT_Program>(),
            extension_start: ptr::null_mut(),
            code: mlir.as_ptr().cast::<std::ffi::c_char>().cast_mut(),
            code_size: mlir.len(),
            format: fmt.as_ptr().cast::<std::ffi::c_char>(),
            format_size: fmt.len(),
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
        let loaded = comp_args.executable;
        let n_devs = (*loaded).device_ptrs.len();
        let null_arg_row: [*const PJRT_Buffer; 1] = [ptr::null()];
        let arg_rows: Vec<*const *const PJRT_Buffer> = vec![null_arg_row.as_ptr(); n_devs];
        let mut out_slots: Vec<[*mut PJRT_Buffer; 1]> = vec![[ptr::null_mut()]; n_devs];
        let mut out_rows: Vec<*mut *mut PJRT_Buffer> =
            out_slots.iter_mut().map(|r| r.as_mut_ptr()).collect();
        let mut exec_args = PJRT_LoadedExecutable_Execute_Args {
            struct_size: size_of::<PJRT_LoadedExecutable_Execute_Args>(),
            extension_start: ptr::null_mut(),
            executable: loaded,
            options: ptr::null_mut(),
            argument_lists: arg_rows.as_ptr(),
            num_devices: n_devs,
            num_args: 1,
            output_lists: out_rows.as_mut_ptr(),
            device_complete_events: ptr::null_mut(),
            execute_device: ptr::null_mut(),
        };
        let err_ptr = PJRT_LoadedExecutable_Execute(ptr::addr_of_mut!(exec_args).cast());
        assert!(!err_ptr.is_null());
        drop(Box::from_raw(err_ptr));

        // Subset multi-device (`1 < num_devices < addressable_devices.len()`) with non-null `device_complete_events`
        let mut sub_ev_ptrs: [*mut crate::pjrt_types::PJRT_Event; 2] = [ptr::null_mut(); 2];
        exec_args.num_devices = 2;
        exec_args.device_complete_events = sub_ev_ptrs.as_mut_ptr();
        let sub_err = PJRT_LoadedExecutable_Execute(ptr::addr_of_mut!(exec_args).cast());
        assert!(!sub_err.is_null());
        drop(Box::from_raw(sub_err));

        let mut del_exec = PJRT_LoadedExecutable_Destroy_Args {
            struct_size: size_of::<PJRT_LoadedExecutable_Destroy_Args>(),
            extension_start: ptr::null_mut(),
            executable: loaded,
        };
        assert!(PJRT_LoadedExecutable_Destroy(ptr::addr_of_mut!(del_exec).cast()).is_null());
        let mut destroy_cli = PJRT_Client_Destroy_Args {
            struct_size: size_of::<PJRT_Client_Destroy_Args>(),
            extension_start: ptr::null_mut(),
            client,
        };
        assert!(PJRT_Client_Destroy(ptr::addr_of_mut!(destroy_cli).cast()).is_null());

        let reg_ev = crate::pjrt_helpers::box_registered_handle(crate::pjrt_types::PJRT_Event {
            inner: libtpu_core::pjrt::PjrtCoreEvent::ready_ok(),
        });
        let pooled_ev = crate::pjrt_helpers::box_ready_event();
        let mut ev_del = crate::pjrt_types::PJRT_Event_Destroy_Args {
            struct_size: size_of::<crate::pjrt_types::PJRT_Event_Destroy_Args>(),
            extension_start: ptr::null_mut(),
            event: pooled_ev,
        };
        assert!(crate::PJRT_Event_Destroy(ptr::addr_of_mut!(ev_del).cast()).is_null());
        ev_del.event = reg_ev;
        assert!(crate::PJRT_Event_Destroy(ptr::addr_of_mut!(ev_del).cast()).is_null());
    }
}
