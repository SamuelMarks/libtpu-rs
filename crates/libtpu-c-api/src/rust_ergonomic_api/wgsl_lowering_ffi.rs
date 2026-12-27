//! Panic-contained (`ffi_catch_unwind`) C11 FFI entrypoint lowering MLIR / `StableHLO` / `HLO`
//! modules into serialized `libtpu.ext.WgslExecutableBundleProto` wire bytes (`wgsl_lowering_ffi.rs`, §9.3).
//!
//! Operates directly on `libtpu_core::hal::wgsl::lower_compiled_program_to_wgsl_bundle` without
//! linking `wgpu` or `wasm-bindgen` into `libtpu-c-api`, preserving zero shared-library footprint growth.

use std::ffi::c_char;
use std::ptr;

use libtpu_core::compiler::CompiledProgram;
use libtpu_core::error::{LibTpuError, LibTpuResult};
use libtpu_core::hal::wgsl::lower_compiled_program_to_wgsl_bundle;
use libtpu_core::proto::ProtoSchemaMessage as _;
use libtpu_core::types::{TpuGeneration, WgpuAdapterFeatureMask, WgslDispatchMode};

use crate::rust_ergonomic_api::{c_status_err, c_status_ok};
use crate::tpu_driver_types::LibTpuCStatus;

/// `#[repr(C)]` argument envelope for [`libtpu_rs_lower_hlo_to_wgsl_bundle_proto`] (`LibTpuLowerWgslBundleArgs`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct LibTpuLowerWgslBundleArgs {
    /// Byte size of [`LibTpuLowerWgslBundleArgs`] (`80` on 64-bit targets, `48` on 32-bit `wasm32`).
    pub struct_size: usize,
    /// Optional UTF-8 program format pointer (`"mlir"`, `"hlo"`, `"hlo_with_config"`; `NULL` defaults to `"mlir"`).
    pub format_ptr: *const c_char,
    /// Byte length of `format_ptr` (`0` defaults to `"mlir"`).
    pub format_len: usize,
    /// Non-null pointer to textual or binary MLIR / `StableHLO` / `VHLO` / `HLO` bytes.
    pub code_ptr: *const u8,
    /// Byte length of `code_ptr` (`> 0`).
    pub code_len: usize,
    /// Target [`TpuGeneration`] discriminant (`2`=`V2`, `3`=`V3`, `4`=`V4`, `5`=`V5e`, `6`=`V5p`, `7`=`V6e`, `8`=`V7x`, `9`=`V4Lite`).
    pub tpu_generation: i32,
    /// Target [`WgslDispatchMode`] discriminant (`0`=`Auto`, `1`=`FusedStructuredKernels`, `2`=`RawVliwBitstreamVm`, `3`=`WasmSimd128CpuFallback`).
    pub wgsl_dispatch_mode: u32,
    /// Bitmask of [`WgpuAdapterFeatureMask`] flags (`1 = SHADER_F16`, `2 = TIMESTAMP_QUERY`).
    pub adapter_feature_mask: u32,
    /// Number of participating virtual TPU shards (`0` is clamped to `1`).
    pub num_shards: u32,
    /// Optional destination buffer receiving serialized `WgslExecutableBundleProto` bytes (`NULL` queries size only).
    pub out_bytes: *mut u8,
    /// Byte capacity of `out_bytes`.
    pub max_out_len: usize,
    /// Non-null output pointer receiving the full serialized `WgslExecutableBundleProto` byte length.
    pub actual_out_len: *mut usize,
}

#[cfg(target_pointer_width = "64")]
const _: () = assert!(size_of::<LibTpuLowerWgslBundleArgs>() == 80);

#[cfg(target_pointer_width = "32")]
const _: () = assert!(size_of::<LibTpuLowerWgslBundleArgs>() == 48);

/// Decodes a numeric `tpu_generation` discriminant into [`TpuGeneration`].
///
/// # Arguments
///
/// * `raw` - Numeric [`TpuGeneration`] discriminant (`2..=9`).
///
/// # Errors
///
/// Returns [`LibTpuError::InvalidArgument`] if `raw` does not match a known [`TpuGeneration`].
fn decode_ffi_tpu_generation(raw: i32) -> LibTpuResult<TpuGeneration> {
    match raw {
        2 => Ok(TpuGeneration::V2),
        3 => Ok(TpuGeneration::V3),
        4 => Ok(TpuGeneration::V4),
        5 => Ok(TpuGeneration::V5e),
        6 => Ok(TpuGeneration::V5p),
        7 => Ok(TpuGeneration::V6e),
        8 => Ok(TpuGeneration::V7x),
        9 => Ok(TpuGeneration::V4Lite),
        _ => Err(LibTpuError::InvalidArgument {
            parameter: "tpu_generation",
            reason: format!("Unknown TpuGeneration discriminant {raw} (expected 2..=9)"),
        }),
    }
}

/// Decodes a numeric `wgsl_dispatch_mode` discriminant (`0..=3`) into [`WgslDispatchMode`].
///
/// # Arguments
///
/// * `raw` - Numeric [`WgslDispatchMode`] discriminant (`0..=3`).
///
/// # Errors
///
/// Returns [`LibTpuError::InvalidArgument`] if `raw > 3`.
fn decode_ffi_wgsl_dispatch_mode(raw: u32) -> LibTpuResult<WgslDispatchMode> {
    match raw {
        0 => Ok(WgslDispatchMode::Auto),
        1 => Ok(WgslDispatchMode::FusedStructuredKernels),
        2 => Ok(WgslDispatchMode::RawVliwBitstreamVm),
        3 => Ok(WgslDispatchMode::WasmSimd128CpuFallback),
        _ => Err(LibTpuError::InvalidArgument {
            parameter: "wgsl_dispatch_mode",
            reason: format!("Unknown WgslDispatchMode discriminant {raw} (expected 0..=3)"),
        }),
    }
}

/// Encodes a pre-compiled [`CompiledProgram`] into serialized `WgslExecutableBundleProto` wire bytes.
///
/// # Arguments
///
/// * `program` - Lowered [`CompiledProgram`].
/// * `tpu_gen` - Target [`TpuGeneration`].
/// * `mode` - Target [`WgslDispatchMode`].
/// * `feat` - Negotiated [`WgpuAdapterFeatureMask`].
/// * `num_shards` - Participating virtual TPU shard count (`0` defaults to `1`).
///
/// # Errors
///
/// Returns [`LibTpuError`] if `WGSL` shader lowering fails.
fn encode_program_wgsl_bundle_proto(
    program: &CompiledProgram,
    tpu_gen: TpuGeneration,
    mode: WgslDispatchMode,
    feat: WgpuAdapterFeatureMask,
    num_shards: u32,
) -> LibTpuResult<Vec<u8>> {
    let bundle = lower_compiled_program_to_wgsl_bundle(
        program,
        tpu_gen,
        mode,
        feat,
        num_shards.max(1),
        false,
    )?;
    Ok(bundle.encode_proto())
}

/// Compiles `code_bytes` (`format_str`) and lowers it into serialized `WgslExecutableBundleProto` wire bytes.
///
/// # Arguments
///
/// * `format_str` - Program format (`"mlir"`, `"hlo"`, or `"hlo_with_config"`).
/// * `code_bytes` - Program source or MLIR bytecode bytes.
/// * `tpu_generation` - Numeric [`TpuGeneration`] discriminant.
/// * `wgsl_dispatch_mode` - Numeric [`WgslDispatchMode`] discriminant.
/// * `adapter_feature_mask` - Bitmask of [`WgpuAdapterFeatureMask`] flags.
/// * `num_shards` - Participating virtual TPU shard count (`0` defaults to `1`).
///
/// # Errors
///
/// Returns [`LibTpuError`] if parameters are invalid or compilation/WGSL lowering fails.
fn lower_hlo_to_wgsl_bundle_proto_bytes(
    format_str: &str,
    code_bytes: &[u8],
    tpu_generation: i32,
    wgsl_dispatch_mode: u32,
    adapter_feature_mask: u32,
    num_shards: u32,
) -> LibTpuResult<Vec<u8>> {
    if code_bytes.is_empty() {
        return Err(LibTpuError::InvalidArgument {
            parameter: "code_ptr",
            reason: String::from("Program code payload must be non-empty"),
        });
    }
    let tpu_gen = decode_ffi_tpu_generation(tpu_generation)?;
    let mode = decode_ffi_wgsl_dispatch_mode(wgsl_dispatch_mode)?;
    let feat = WgpuAdapterFeatureMask::from_bits_truncate(adapter_feature_mask);
    let eff_fmt = if format_str.trim().is_empty() {
        "mlir"
    } else {
        format_str.trim()
    };
    let program = CompiledProgram::compile(eff_fmt, code_bytes, &[])?;
    encode_program_wgsl_bundle_proto(&program, tpu_gen, mode, feat, num_shards)
}

/// Lowers an MLIR / `StableHLO` / `VHLO` / `HLO` module directly into serialized
/// `libtpu.ext.WgslExecutableBundleProto` wire bytes (`libtpu_rs_lower_hlo_to_wgsl_bundle_proto`, §9.3).
///
/// # Arguments
///
/// * `args` - Mutable pointer to a populated [`LibTpuLowerWgslBundleArgs`].
///
/// # Safety
///
/// `args` must be null or point to a valid [`LibTpuLowerWgslBundleArgs`] whose non-null buffer
/// pointers (`format_ptr`, `code_ptr`, `out_bytes`, `actual_out_len`) satisfy their declared lengths.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn libtpu_rs_lower_hlo_to_wgsl_bundle_proto(
    args: *mut LibTpuLowerWgslBundleArgs,
) -> LibTpuCStatus {
    crate::pjrt_helpers::ffi_catch_unwind(
        LibTpuCStatus {
            code: 13,
            message: ptr::null_mut(),
        },
        || {
            // SAFETY: `args.as_mut()` checks for null before dereferencing.
            let Some(args_ref) = (unsafe { args.as_mut() }) else {
                return c_status_err(&LibTpuError::NullPointer { parameter: "args" });
            };
            if args_ref.struct_size < size_of::<LibTpuLowerWgslBundleArgs>() {
                return c_status_err(&LibTpuError::StructSizeMismatch {
                    struct_name: "LibTpuLowerWgslBundleArgs",
                    expected: size_of::<LibTpuLowerWgslBundleArgs>(),
                    actual: args_ref.struct_size,
                });
            }
            if args_ref.code_ptr.is_null() || args_ref.actual_out_len.is_null() {
                return c_status_err(&LibTpuError::NullPointer {
                    parameter: "code_ptr_or_actual_out_len",
                });
            }
            let fmt_str = if args_ref.format_ptr.is_null() || args_ref.format_len == 0 {
                "mlir"
            } else {
                // SAFETY: `format_ptr` is non-null with `format_len` bytes.
                let raw_fmt = unsafe {
                    std::slice::from_raw_parts(
                        args_ref.format_ptr.cast::<u8>(),
                        args_ref.format_len,
                    )
                };
                match std::str::from_utf8(raw_fmt) {
                    Ok(s) => s,
                    Err(_) => {
                        return c_status_err(&LibTpuError::InvalidArgument {
                            parameter: "format_ptr",
                            reason: String::from("format_ptr is not valid UTF-8"),
                        });
                    }
                }
            };
            // SAFETY: `code_ptr` was verified non-null above with `code_len` bytes.
            let code_slice =
                unsafe { std::slice::from_raw_parts(args_ref.code_ptr, args_ref.code_len) };
            match lower_hlo_to_wgsl_bundle_proto_bytes(
                fmt_str,
                code_slice,
                args_ref.tpu_generation,
                args_ref.wgsl_dispatch_mode,
                args_ref.adapter_feature_mask,
                args_ref.num_shards,
            ) {
                Ok(encoded) => {
                    // SAFETY: `actual_out_len` was verified non-null above.
                    unsafe {
                        *args_ref.actual_out_len = encoded.len();
                    }
                    if !args_ref.out_bytes.is_null() && args_ref.max_out_len > 0 {
                        let copy_len = args_ref.max_out_len.min(encoded.len());
                        // SAFETY: `out_bytes` is non-null with `max_out_len >= copy_len` capacity.
                        unsafe {
                            ptr::copy_nonoverlapping(
                                encoded.as_ptr(),
                                args_ref.out_bytes,
                                copy_len,
                            );
                        }
                    }
                    c_status_ok()
                }
                Err(err) => c_status_err(&err),
            }
        },
    )
}

#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    //! 100% branch-covered unit tests for [`libtpu_rs_lower_hlo_to_wgsl_bundle_proto`].
    use libtpu_core::proto::{ProtoSchemaMessage as _, WgslExecutableBundleProto};

    use super::*;
    use crate::rust_ergonomic_api::libtpu_rs_status_free;

    #[test]
    fn verifies_lower_hlo_to_wgsl_bundle_proto_all_validation_and_generation_branches() {
        // 1. Null `args`
        // SAFETY: Passing null explicitly tests the null-pointer guard.
        let st_null = unsafe { libtpu_rs_lower_hlo_to_wgsl_bundle_proto(ptr::null_mut()) };
        assert_ne!(st_null.code, 0);
        // SAFETY: `st_null` was returned by `libtpu_rs_lower_hlo_to_wgsl_bundle_proto`.
        unsafe { libtpu_rs_status_free(st_null) };

        let mlir = br"
module @ffi_wgsl {
  func.func @main(%a: tensor<4xf32>, %b: tensor<4xf32>) -> tensor<4xf32> {
    %0 = stablehlo.add %a, %b : tensor<4xf32>
    return %0 : tensor<4xf32>
  }
}
";
        let mut actual_len: usize = 0;

        // 2. `struct_size` too small
        let mut bad_sz = LibTpuLowerWgslBundleArgs {
            struct_size: 8,
            format_ptr: ptr::null(),
            format_len: 0,
            code_ptr: mlir.as_ptr(),
            code_len: mlir.len(),
            tpu_generation: 7,
            wgsl_dispatch_mode: 0,
            adapter_feature_mask: 0,
            num_shards: 1,
            out_bytes: ptr::null_mut(),
            max_out_len: 0,
            actual_out_len: ptr::addr_of_mut!(actual_len),
        };
        // SAFETY: `bad_sz` is a valid stack struct.
        let st_sz = unsafe { libtpu_rs_lower_hlo_to_wgsl_bundle_proto(ptr::addr_of_mut!(bad_sz)) };
        assert_ne!(st_sz.code, 0);
        // SAFETY: Freeing owned status message.
        unsafe { libtpu_rs_status_free(st_sz) };

        // 3. Null `code_ptr` or `actual_out_len`
        let mut null_code = bad_sz;
        null_code.struct_size = size_of::<LibTpuLowerWgslBundleArgs>();
        null_code.code_ptr = ptr::null();
        // SAFETY: `null_code` is a valid stack struct.
        let status_null_code =
            unsafe { libtpu_rs_lower_hlo_to_wgsl_bundle_proto(ptr::addr_of_mut!(null_code)) };
        assert_ne!(status_null_code.code, 0);
        // SAFETY: Freeing owned status message.
        unsafe { libtpu_rs_status_free(status_null_code) };

        let mut null_out = bad_sz;
        null_out.struct_size = size_of::<LibTpuLowerWgslBundleArgs>();
        null_out.actual_out_len = ptr::null_mut();
        // SAFETY: `null_out` is a valid stack struct.
        let status_null_out =
            unsafe { libtpu_rs_lower_hlo_to_wgsl_bundle_proto(ptr::addr_of_mut!(null_out)) };
        assert_ne!(status_null_out.code, 0);
        // SAFETY: Freeing owned status message.
        unsafe { libtpu_rs_status_free(status_null_out) };

        // 4. Invalid UTF-8 `format_ptr`
        let invalid_utf8: [u8; 2] = [0xFF, 0xFE];
        let mut bad_fmt = bad_sz;
        bad_fmt.struct_size = size_of::<LibTpuLowerWgslBundleArgs>();
        bad_fmt.format_ptr = invalid_utf8.as_ptr().cast::<c_char>();
        bad_fmt.format_len = invalid_utf8.len();
        // SAFETY: `bad_fmt` pointers are valid stack slices.
        let st_fmt =
            unsafe { libtpu_rs_lower_hlo_to_wgsl_bundle_proto(ptr::addr_of_mut!(bad_fmt)) };
        assert_ne!(st_fmt.code, 0);
        // SAFETY: Freeing owned status message.
        unsafe { libtpu_rs_status_free(st_fmt) };

        // 5. Empty `code_len == 0`, invalid `tpu_generation`, invalid `wgsl_dispatch_mode`, andwhitespace format
        assert!(lower_hlo_to_wgsl_bundle_proto_bytes("   ", &[], 7, 0, 0, 1).is_err());
        assert!(lower_hlo_to_wgsl_bundle_proto_bytes("   ", mlir, 99, 0, 0, 1).is_err());
        assert!(lower_hlo_to_wgsl_bundle_proto_bytes("mlir", mlir, 7, 99, 0, 1).is_err());
        assert!(lower_hlo_to_wgsl_bundle_proto_bytes("   ", mlir, 7, 3, 0, 0).is_ok());

        // Exercise all valid generations (2..=9) and modes (0..=3)
        for g in 2..=9 {
            assert!(decode_ffi_tpu_generation(g).is_ok());
        }
        for m in 0..=3 {
            assert!(decode_ffi_wgsl_dispatch_mode(m).is_ok());
        }

        // 6. Two-call size query + full serialized `WgslExecutableBundleProto` decode
        let fmt_bytes = b"mlir";
        let mut ok_args = LibTpuLowerWgslBundleArgs {
            struct_size: size_of::<LibTpuLowerWgslBundleArgs>(),
            format_ptr: fmt_bytes.as_ptr().cast::<c_char>(),
            format_len: fmt_bytes.len(),
            code_ptr: mlir.as_ptr(),
            code_len: mlir.len(),
            tpu_generation: 8,
            wgsl_dispatch_mode: 2,
            adapter_feature_mask: 1,
            num_shards: 2,
            out_bytes: ptr::null_mut(),
            max_out_len: 0,
            actual_out_len: ptr::addr_of_mut!(actual_len),
        };
        // SAFETY: `ok_args` pointers are valid.
        let st1 = unsafe { libtpu_rs_lower_hlo_to_wgsl_bundle_proto(ptr::addr_of_mut!(ok_args)) };
        assert_eq!(st1.code, 0);
        assert!(actual_len > 32);

        let mut out_buf = vec![0_u8; actual_len];
        ok_args.out_bytes = out_buf.as_mut_ptr();
        ok_args.max_out_len = out_buf.len();
        // SAFETY: `out_buf` has `actual_len` capacity.
        let st2 = unsafe { libtpu_rs_lower_hlo_to_wgsl_bundle_proto(ptr::addr_of_mut!(ok_args)) };
        assert_eq!(st2.code, 0);
        let decoded = WgslExecutableBundleProto::decode_proto(&out_buf);
        assert!(decoded.is_ok_and(|b| b.requires_raw_vliw_vm && !b.stages.is_empty()));

        // 7. Null `format_ptr` with non-zero `format_len`, non-null `format_ptr` with `format_len = 0`,
        //    non-null `out_bytes` with `max_out_len = 0`, and `encode_program_wgsl_bundle_proto` lowering `Err`
        let mut null_fmt_args = ok_args;
        null_fmt_args.format_ptr = ptr::null();
        null_fmt_args.format_len = 4;
        null_fmt_args.out_bytes = out_buf.as_mut_ptr();
        null_fmt_args.max_out_len = 0;
        // SAFETY: `null_fmt_args` pointers are valid.
        let st_null_fmt =
            unsafe { libtpu_rs_lower_hlo_to_wgsl_bundle_proto(ptr::addr_of_mut!(null_fmt_args)) };
        assert_eq!(st_null_fmt.code, 0);

        let mut zero_fmt_len_args = ok_args;
        zero_fmt_len_args.format_len = 0;
        // SAFETY: `zero_fmt_len_args` pointers are valid.
        let st_zero_fmt = unsafe {
            libtpu_rs_lower_hlo_to_wgsl_bundle_proto(ptr::addr_of_mut!(zero_fmt_len_args))
        };
        assert_eq!(st_zero_fmt.code, 0);

        if let Ok(mut bad_prog) = CompiledProgram::compile("mlir", mlir, &[]) {
            if let Some(first_bundle) = bad_prog.instruction_bundles.first_mut()
                && let Some(sh) = first_bundle.attrs.output_shape.as_mut()
            {
                sh.element_type = libtpu_core::types::ElementType::Invalid;
            }
            assert!(
                encode_program_wgsl_bundle_proto(
                    &bad_prog,
                    TpuGeneration::V6e,
                    WgslDispatchMode::FusedStructuredKernels,
                    WgpuAdapterFeatureMask::empty(),
                    1,
                )
                .is_err()
            );
        }

        // 8. Compile error branch through FFI (unsupported program format)
        let bad_fmt_name = b"unsupported_format";
        ok_args.format_ptr = bad_fmt_name.as_ptr().cast::<c_char>();
        ok_args.format_len = bad_fmt_name.len();
        // SAFETY: `bad_mlir` is valid.
        let st_comp_err =
            unsafe { libtpu_rs_lower_hlo_to_wgsl_bundle_proto(ptr::addr_of_mut!(ok_args)) };
        assert_ne!(st_comp_err.code, 0);
        // SAFETY: Freeing owned error message.
        unsafe { libtpu_rs_status_free(st_comp_err) };
    }
}
