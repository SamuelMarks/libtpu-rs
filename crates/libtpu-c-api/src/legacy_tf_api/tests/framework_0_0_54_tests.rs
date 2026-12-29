//! Unit tests for JAX, `TorchTPU`, and TensorFlow `libtpu==0.0.54` C ABI lifecycles.
#![allow(clippy::similar_names)]
#![allow(clippy::too_many_lines)]

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

#[test]
#[allow(clippy::too_many_lines)]
fn test_phase5_jax_torchtpu_and_tensorflow_0_0_54_lifecycles() {
    /// Dummy `TfTpu` callback incrementing a stack `u32` counter.
    ///
    /// # Arguments
    ///
    /// * `arg` - Writable `u32*` counter pointer.
    ///
    /// # Safety
    ///
    /// `arg` must point to a valid, aligned `u32` value.
    unsafe extern "C" fn tfnpd_test_cb(arg: *mut std::ffi::c_void) {
        // SAFETY: `arg` points to a valid `u32` counter on the stack.
        unsafe {
            *arg.cast::<u32>() += 1;
        }
    }

    // SAFETY: Exercises complete C11 FFI sequences for JAX 0.12.1, TorchTPU 0.3.0, and TensorFlow 2.22.0.
    unsafe {
        // 1. Plugin attributes (`xla_version`, `stablehlo_current_version`, `stablehlo_minimum_version`)
        let mut pattr = crate::pjrt_types::PJRT_Plugin_Attributes_Args {
            struct_size: size_of::<crate::pjrt_types::PJRT_Plugin_Attributes_Args>(),
            extension_start: ptr::null_mut(),
            attributes: ptr::null(),
            num_attributes: 0,
        };
        assert!(
            crate::pjrt_error_api::PJRT_Plugin_Attributes(ptr::addr_of_mut!(pattr).cast())
                .is_null()
        );
        assert_eq!(pattr.num_attributes, 3);
        let attr_slice = std::slice::from_raw_parts(pattr.attributes, pattr.num_attributes);
        let name0 = std::slice::from_raw_parts(
            attr_slice
                .first()
                .map_or(ptr::null(), |a| a.name)
                .cast::<u8>(),
            attr_slice.first().map_or(0, |a| a.name_size),
        );
        assert_eq!(name0, b"xla_version");
        assert_eq!(attr_slice.first().map_or(0, |a| a.value_payload), 2);
        let shlo_cur_ptr = attr_slice
            .get(1)
            .map_or(ptr::null(), |a| a.value_payload as *const i64);
        assert_eq!(std::slice::from_raw_parts(shlo_cur_ptr, 3), &[1, 27, 4]);
        let shlo_min_ptr = attr_slice
            .get(2)
            .map_or(ptr::null(), |a| a.value_payload as *const i64);
        assert_eq!(std::slice::from_raw_parts(shlo_min_ptr, 3), &[0, 9, 0]);

        // 2. TorchTPU client creation with `premapped_buffer_size` option (valid & negative)
        let premap_opts = [
            crate::pjrt_types::PJRT_NamedValue {
                struct_size: size_of::<crate::pjrt_types::PJRT_NamedValue>(),
                extension_start: ptr::null_mut(),
                name: c"premapped_buffer_size".as_ptr(),
                name_size: 21,
                value_type_and_pad: 1,
                value_payload: 134_217_728_usize,
                value_size: 1,
            },
            crate::pjrt_types::PJRT_NamedValue {
                struct_size: size_of::<crate::pjrt_types::PJRT_NamedValue>(),
                extension_start: ptr::null_mut(),
                name: c"maximum_premapped_buffer_size_for_transfers_in_bytes".as_ptr(),
                name_size: 52,
                value_type_and_pad: 1,
                value_payload: usize::from_ne_bytes((-1_i64).to_ne_bytes()),
                value_size: 1,
            },
        ];
        let mut create_args = PJRT_Client_Create_Args {
            struct_size: size_of::<PJRT_Client_Create_Args>(),
            extension_start: ptr::null_mut(),
            create_options: premap_opts.as_ptr().cast(),
            num_options: premap_opts.len(),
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
        assert!(!client.is_null());

        // 3. TorchTPU non-contiguous `byte_strides` H2D upload + D2H verification + error branches
        // Matrix [[1, 2], [3, 4], [5, 6]] in memory transposed to 2x3 [[1, 3, 5], [2, 4, 6]] via strides [4, 8]
        let src_f32 = [1.0_f32, 2.0, 3.0, 4.0, 5.0, 6.0];
        let dims_2x3 = [2_i64, 3];
        let strides_transposed = [4_i64, 8];
        let dev0 = (*client)
            .device_ptrs
            .first()
            .copied()
            .unwrap_or(ptr::null_mut());
        let mut h2d_args = crate::pjrt_types::PJRT_Client_BufferFromHostBuffer_Args {
            struct_size: size_of::<crate::pjrt_types::PJRT_Client_BufferFromHostBuffer_Args>(),
            extension_start: ptr::null_mut(),
            client,
            data: src_f32.as_ptr().cast(),
            element_type: 11, // F32
            pad0: 0,
            dims: dims_2x3.as_ptr(),
            num_dims: 2,
            byte_strides: strides_transposed.as_ptr(),
            num_byte_strides: 2,
            host_buffer_semantics: 0,
            pad1: 0,
            device: dev0,
            memory: ptr::null_mut(),
            device_layout: ptr::null(),
            done_with_host_buffer: ptr::null_mut(),
            out_buffer: ptr::null_mut(),
        };
        assert!(
            crate::pjrt_client_api::PJRT_Client_BufferFromHostBuffer(
                ptr::addr_of_mut!(h2d_args).cast()
            )
            .is_null()
        );
        let mut dst_f32 = [0.0_f32; 6];
        let mut d2h_args = crate::pjrt_types::PJRT_Buffer_ToHostBuffer_Args {
            struct_size: size_of::<crate::pjrt_types::PJRT_Buffer_ToHostBuffer_Args>(),
            extension_start: ptr::null_mut(),
            src: h2d_args.out_buffer,
            host_layout: ptr::null_mut(),
            dst: dst_f32.as_mut_ptr().cast(),
            dst_size: size_of_val(&dst_f32),
            event: ptr::null_mut(),
        };
        assert!(
            crate::pjrt_buffer_api::PJRT_Buffer_ToHostBuffer(ptr::addr_of_mut!(d2h_args).cast())
                .is_null()
        );
        assert_eq!(dst_f32, [1.0, 3.0, 5.0, 2.0, 4.0, 6.0]);
        crate::rust_ergonomic_api::libtpu_rs_buffer_destroy(h2d_args.out_buffer);

        // Broadcast stride 0 + extent-1 axis (`dims = [2, 1, 3]`, `strides = [0, 999, 4]`)
        let dims_bcast = [2_i64, 1, 3];
        let strides_bcast = [0_i64, -999, 4];
        h2d_args.dims = dims_bcast.as_ptr();
        h2d_args.num_dims = 3;
        h2d_args.byte_strides = strides_bcast.as_ptr();
        h2d_args.num_byte_strides = 3;
        assert!(
            crate::pjrt_client_api::PJRT_Client_BufferFromHostBuffer(
                ptr::addr_of_mut!(h2d_args).cast()
            )
            .is_null()
        );
        d2h_args.src = h2d_args.out_buffer;
        dst_f32 = [0.0; 6];
        assert!(
            crate::pjrt_buffer_api::PJRT_Buffer_ToHostBuffer(ptr::addr_of_mut!(d2h_args).cast())
                .is_null()
        );
        assert_eq!(dst_f32, [1.0, 2.0, 3.0, 1.0, 2.0, 3.0]);
        crate::rust_ergonomic_api::libtpu_rs_buffer_destroy(h2d_args.out_buffer);

        // Compact row-major explicit strides (`dims = [2, 1, 3]`, `strides = [12, 99, 4]`)
        let strides_compact = [12_i64, 99, 4];
        h2d_args.byte_strides = strides_compact.as_ptr();
        assert!(
            crate::pjrt_client_api::PJRT_Client_BufferFromHostBuffer(
                ptr::addr_of_mut!(h2d_args).cast()
            )
            .is_null()
        );
        crate::rust_ergonomic_api::libtpu_rs_buffer_destroy(h2d_args.out_buffer);

        // Zero-length tensor with strides (`dims = [0, 3]`, `strides = [12, 4]`) & sub-byte `S4` (`element_type = 21`)
        let dims_zero = [0_i64, 3];
        let strides_2d = [12_i64, 4];
        h2d_args.dims = dims_zero.as_ptr();
        h2d_args.num_dims = 2;
        h2d_args.byte_strides = strides_2d.as_ptr();
        h2d_args.num_byte_strides = 2;
        assert!(
            crate::pjrt_client_api::PJRT_Client_BufferFromHostBuffer(
                ptr::addr_of_mut!(h2d_args).cast()
            )
            .is_null()
        );
        crate::rust_ergonomic_api::libtpu_rs_buffer_destroy(h2d_args.out_buffer);

        // Zero-length tensor with non-null `byte_strides` and `num_byte_strides == 0`, plus non-zero tensor with `num_byte_strides == 0`
        h2d_args.num_byte_strides = 0;
        assert!(
            crate::pjrt_client_api::PJRT_Client_BufferFromHostBuffer(
                ptr::addr_of_mut!(h2d_args).cast()
            )
            .is_null()
        );
        crate::rust_ergonomic_api::libtpu_rs_buffer_destroy(h2d_args.out_buffer);
        h2d_args.dims = dims_2x3.as_ptr();
        assert!(
            crate::pjrt_client_api::PJRT_Client_BufferFromHostBuffer(
                ptr::addr_of_mut!(h2d_args).cast()
            )
            .is_null()
        );
        crate::rust_ergonomic_api::libtpu_rs_buffer_destroy(h2d_args.out_buffer);
        h2d_args.num_byte_strides = 2;

        let dims_s4 = [2_i64, 2];
        let strides_s4 = [1_i64, 1];
        h2d_args.element_type = 21; // S4 (`bit_width == 4 < 8`)
        h2d_args.dims = dims_s4.as_ptr();
        h2d_args.byte_strides = strides_s4.as_ptr();
        assert!(
            crate::pjrt_client_api::PJRT_Client_BufferFromHostBuffer(
                ptr::addr_of_mut!(h2d_args).cast()
            )
            .is_null()
        );
        crate::rust_ergonomic_api::libtpu_rs_buffer_destroy(h2d_args.out_buffer);

        // Error branches: mismatched `num_byte_strides`, negative stride on `dim > 1`, overflow stride
        h2d_args.element_type = 11;
        h2d_args.dims = dims_2x3.as_ptr();
        h2d_args.num_dims = 2;
        h2d_args.num_byte_strides = 1;
        let err_mismatch = crate::pjrt_client_api::PJRT_Client_BufferFromHostBuffer(
            ptr::addr_of_mut!(h2d_args).cast(),
        );
        assert!(!err_mismatch.is_null());
        drop(Box::from_raw(err_mismatch));

        // 0.0.55 StridedGatherProto negative-stride view (`data` at row 1 `&src_f32[3]`, `strides = [-12, 4]`)
        let neg_view_strides = [-12_i64, 4];
        h2d_args.data = src_f32.as_ptr().add(3).cast();
        h2d_args.byte_strides = neg_view_strides.as_ptr();
        h2d_args.num_byte_strides = 2;
        assert!(
            crate::pjrt_client_api::PJRT_Client_BufferFromHostBuffer(
                ptr::addr_of_mut!(h2d_args).cast()
            )
            .is_null()
        );
        d2h_args.src = h2d_args.out_buffer;
        dst_f32 = [0.0; 6];
        assert!(
            crate::pjrt_buffer_api::PJRT_Buffer_ToHostBuffer(ptr::addr_of_mut!(d2h_args).cast())
                .is_null()
        );
        assert_eq!(dst_f32, [4.0, 5.0, 6.0, 1.0, 2.0, 3.0]);
        crate::rust_ergonomic_api::libtpu_rs_buffer_destroy(h2d_args.out_buffer);
        h2d_args.data = src_f32.as_ptr().cast();

        // Overflowing negative stride (`i64::MIN`) must fail with `StridedGatherPlanInvalid`
        let neg_ovf_strides = [i64::MIN, 4];
        h2d_args.byte_strides = neg_ovf_strides.as_ptr();
        h2d_args.num_byte_strides = 2;
        let err_neg = crate::pjrt_client_api::PJRT_Client_BufferFromHostBuffer(
            ptr::addr_of_mut!(h2d_args).cast(),
        );
        assert!(!err_neg.is_null());
        drop(Box::from_raw(err_neg));

        let dims_4 = [4_i64];
        let huge_stride = [i64::MAX];
        h2d_args.dims = dims_4.as_ptr();
        h2d_args.num_dims = 1;
        h2d_args.byte_strides = huge_stride.as_ptr();
        h2d_args.num_byte_strides = 1;
        let err_ovf = crate::pjrt_client_api::PJRT_Client_BufferFromHostBuffer(
            ptr::addr_of_mut!(h2d_args).cast(),
        );
        assert!(!err_ovf.is_null());
        drop(Box::from_raw(err_ovf));

        // 4. JAX 0.12.1 Shardy + Pallas Mosaic compile (`tpu.prng_random_bits`, `tpu.region`, `sdy.manual_computation`)
        let jax_0_12_1_mlir = br#"
module @jax_0_12_1_pallas {
  sdy.mesh @mesh = <["data"=2, "model"=2]>
  func.func @main(%arg0: tensor<4xf32>) -> tensor<4xf32> {
%0 = "tpu.prng_random_bits"(%arg0) : (tensor<4xf32>) -> tensor<4xf32>
%1 = "tpu.bitcast"(%0) : (tensor<4xf32>) -> tensor<4xf32>
%2 = stablehlo.add %arg0, %1 : tensor<4xf32>
return %2 : tensor<4xf32>
  }
}
"#;
        let prog = crate::pjrt_types::PJRT_Program {
            struct_size: size_of::<crate::pjrt_types::PJRT_Program>(),
            extension_start: ptr::null_mut(),
            code: jax_0_12_1_mlir.as_ptr().cast_mut().cast(),
            code_size: jax_0_12_1_mlir.len(),
            format: c"mlir".as_ptr(),
            format_size: 4,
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
        assert!(
            crate::pjrt_client_api::PJRT_Client_Compile(ptr::addr_of_mut!(comp_args).cast())
                .is_null()
        );
        assert!(!comp_args.executable.is_null());
        let mut lex_del = crate::pjrt_types::PJRT_LoadedExecutable_Destroy_Args {
            struct_size: size_of::<crate::pjrt_types::PJRT_LoadedExecutable_Destroy_Args>(),
            extension_start: ptr::null_mut(),
            executable: comp_args.executable,
        };
        assert!(
            crate::pjrt_executable_api::PJRT_LoadedExecutable_Destroy(
                ptr::addr_of_mut!(lex_del).cast()
            )
            .is_null()
        );

        // 5. TensorFlow 2.22.0 `TFNPD_Api` full 19-slot exercise
        let mut tfnpd_p = TFNPD_PluginParams {
            struct_size: size_of::<TFNPD_PluginParams>(),
            priv_data: ptr::null_mut(),
            device_type: ptr::null(),
            compilation_device_name: ptr::null(),
            priority: 0,
            is_pluggable_device: true,
            use_pjrt_on_demand_compile: false,
            pad: 0,
        };
        let api = &*TFNPD_InitPlugin(ptr::addr_of_mut!(tfnpd_p), ptr::null_mut());
        (api.tfnpd_init_plugin_internal_device_states)(ptr::null_mut());
        assert!((api.tfnpd_get_device_count)(ptr::null_mut()) >= 1);

        let ev = (api.tfnpd_new_device_event)();
        assert!(!ev.is_null());
        assert!((api.tfnpd_device_event_is_ready)(ev));
        assert!((api.tfnpd_device_event_is_ready)(ptr::null_mut()));
        (api.tfnpd_device_event_await)(ev, ptr::null_mut());
        (api.tfnpd_device_event_await)(ptr::null_mut(), ptr::null_mut());
        let mut cb_hits = 0_u32;
        (api.tfnpd_device_event_and_then)(
            ev,
            Some(tfnpd_test_cb),
            ptr::addr_of_mut!(cb_hits).cast(),
        );
        (api.tfnpd_device_event_and_then)(ev, None, ptr::null_mut());
        assert_eq!(cb_hits, 1);
        (api.tfnpd_device_event_delete)(ev);
        (api.tfnpd_device_event_delete)(ptr::null_mut());

        let alloc = (api.tfnpd_device_allocator_create)(0);
        assert!(!alloc.is_null());
        assert_eq!(
            CStr::from_ptr((api.tfnpd_device_allocator_name)(alloc)).to_bytes(),
            b"TPU"
        );
        assert!((api.tfnpd_device_allocator_allocates_opaque_handle)(alloc));
        assert!((api.tfnpd_device_allocate_raw)(alloc, 64, 0).is_null());
        assert!((api.tfnpd_device_allocate_raw)(alloc, 64, usize::MAX).is_null());
        assert!((api.tfnpd_device_allocate_raw)(alloc, usize::MAX, 64).is_null());
        assert!((api.tfnpd_device_allocate_raw)(alloc, 1_usize << 63, 64).is_null());
        let mem_raw = (api.tfnpd_device_allocate_raw)(alloc, 64, 256);
        assert!(!mem_raw.is_null());
        (api.tfnpd_device_deallocate_raw)(alloc, mem_raw);
        (api.tfnpd_device_deallocate_raw)(alloc, ptr::null_mut());
        (api.tfnpd_device_allocator_delete)(alloc);
        (api.tfnpd_device_allocator_delete)(ptr::null_mut());

        let ctx = (api.tfnpd_device_context_create)(0);
        assert!(!ctx.is_null());
        let ev_d2h = (api.tfnpd_device_tensor_to_host_tensor)(
            ctx,
            ptr::null(),
            ptr::null_mut(),
            ptr::null_mut(),
        );
        (api.tfnpd_device_event_delete)(ev_d2h);
        let ev_h2d = (api.tfnpd_host_tensor_to_device_tensor)(
            ctx,
            ptr::null(),
            ptr::null_mut(),
            ptr::null_mut(),
        );
        (api.tfnpd_device_event_delete)(ev_h2d);
        let ev_copy = (api.tfnpd_same_device_tensor_copy)(ctx);
        (api.tfnpd_device_event_delete)(ev_copy);
        (api.tfnpd_device_context_delete)(ctx);
        (api.tfnpd_device_context_delete)(ptr::null_mut());

        let in_dims = [8_i64, 128];
        let mut in_shape = XLA_Shape {
            element_type: 11,
            rank: 2,
            dimensions: in_dims.as_ptr(),
            minor_to_major: [0; 8],
            tile_dims: [0; 2],
        };
        let mut out_shape = in_shape;
        (api.tfnpd_xla_shape_to_device_shape_representation)(
            ptr::addr_of_mut!(in_shape),
            1,
            false,
            0,
            ptr::addr_of_mut!(out_shape),
            ptr::null_mut(),
        );
        assert_eq!(out_shape.tile_dims, [8, 128]);

        let mut destroy_client = PJRT_Client_Destroy_Args {
            struct_size: size_of::<PJRT_Client_Destroy_Args>(),
            extension_start: ptr::null_mut(),
            client,
        };
        assert!(
            crate::pjrt_client_api::PJRT_Client_Destroy(ptr::addr_of_mut!(destroy_client).cast())
                .is_null()
        );
    }
}
