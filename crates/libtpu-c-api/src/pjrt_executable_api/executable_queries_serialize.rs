//! `PJRT_Executable_*` HLO proto export, serialization, `PJRT_Compile`, and memory stats.

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

/// Converts a [`libtpu_core::types::Shape`] into an `OpenXLA` [`libtpu_core::proto::ShapeProto`] with default minor-to-major layout.
///
/// # Arguments
///
/// * `sh` - Core tensor [`libtpu_core::types::Shape`].
pub(super) fn core_shape_to_xla_proto(
    sh: &libtpu_core::types::Shape,
) -> libtpu_core::proto::ShapeProto {
    let rank = sh.dims.len();
    let (minor_to_major, tiles) = match &sh.layout {
        libtpu_core::types::MemoryLayout::Tiled {
            minor_to_major: m2m,
            tile_dims,
            tile_dim_sizes,
        } => {
            let order = if m2m.len() == rank {
                m2m.clone()
            } else {
                (0..rank)
                    .rev()
                    .map(|d| i64::try_from(d).unwrap_or(0))
                    .collect()
            };
            let ts = if tile_dims.is_empty() || rank == 0 {
                Vec::new()
            } else if tile_dim_sizes.len() >= 2 {
                let mut groups = Vec::with_capacity(tile_dim_sizes.len());
                let mut offset = 0_usize;
                for &sz in tile_dim_sizes {
                    let end = (offset + sz).min(tile_dims.len());
                    groups.push(libtpu_core::proto::TileProto {
                        dimensions: tile_dims.get(offset..end).unwrap_or(&[]).to_vec(),
                    });
                    offset = end;
                }
                groups
            } else {
                vec![libtpu_core::proto::TileProto {
                    dimensions: tile_dims.clone(),
                }]
            };
            (order, ts)
        }
        libtpu_core::types::MemoryLayout::Strides { .. } => (
            (0..rank)
                .rev()
                .map(|d| i64::try_from(d).unwrap_or(0))
                .collect(),
            Vec::new(),
        ),
    };
    let is_non_array = matches!(
        sh.element_type,
        libtpu_core::types::ElementType::Tuple
            | libtpu_core::types::ElementType::Token
            | libtpu_core::types::ElementType::Invalid
    );
    let layout = if is_non_array {
        None
    } else {
        Some(Box::new(libtpu_core::proto::LayoutProto {
            minor_to_major,
            tiles,
            ..libtpu_core::proto::LayoutProto::default()
        }))
    };
    libtpu_core::proto::ShapeProto {
        element_type: sh.element_type.to_xla_primitive_type(),
        dimensions: sh.dims.clone(),
        is_dynamic_dimension: vec![false; rank],
        layout,
        ..libtpu_core::proto::ShapeProto::default()
    }
}

/// Builds `parameter` HLO instructions, parameter `ShapeProto`s, names, and operand IDs.
///
/// # Arguments
///
/// * `param_shapes` - Slice of parameter [`libtpu_core::types::Shape`]s.
/// * `param_shardings` - Optional per-parameter `OpShardingProto` entries.
pub(super) fn build_hlo_parameter_instructions(
    param_shapes: &[libtpu_core::types::Shape],
    param_shardings: &[libtpu_core::proto::OpShardingProto],
) -> (
    Vec<libtpu_core::proto::HloInstructionProto>,
    Vec<libtpu_core::proto::ShapeProto>,
    Vec<String>,
    Vec<i64>,
) {
    let mut insts = Vec::with_capacity(param_shapes.len() + 2);
    let mut param_protos = Vec::with_capacity(param_shapes.len());
    let mut param_names = Vec::with_capacity(param_shapes.len());
    let mut operand_ids = Vec::with_capacity(param_shapes.len());
    for (idx, psh) in param_shapes.iter().enumerate() {
        let id = i64::try_from(idx + 1).unwrap_or(1);
        let sp = core_shape_to_xla_proto(psh);
        let pname = format!("Arg_{idx}");
        param_protos.push(sp.clone());
        param_names.push(pname.clone());
        operand_ids.push(id);
        insts.push(libtpu_core::proto::HloInstructionProto {
            name: pname,
            opcode: String::from("parameter"),
            shape: Some(sp),
            id,
            parameter_number: i64::try_from(idx).unwrap_or(0),
            sharding: param_shardings.get(idx).cloned(),
            ..libtpu_core::proto::HloInstructionProto::default()
        });
    }
    (insts, param_protos, param_names, operand_ids)
}

/// Selects global vs local parameter and output shape slices for `HloModuleProto` generation.
///
/// # Arguments
///
/// * `p_opt` - Optional [`libtpu_core::compiler::CompiledProgram`] reference.
/// * `fb_params` - Fallback parameter shapes.
/// * `fb_outs` - Fallback output shapes.
pub(super) fn select_hlo_proto_shapes<'a>(
    p_opt: Option<&'a libtpu_core::compiler::CompiledProgram>,
    fb_params: &'a [libtpu_core::types::Shape],
    fb_outs: &'a [libtpu_core::types::Shape],
) -> (
    &'a [libtpu_core::types::Shape],
    &'a [libtpu_core::types::Shape],
) {
    let Some(p) = p_opt else {
        return (fb_params, fb_outs);
    };
    let use_global =
        !p.explicit_parameter_shardings.is_empty() || !p.explicit_output_shardings.is_empty();
    let ps = if use_global {
        p.global_parameter_shapes.as_slice()
    } else {
        p.parameter_shapes.as_slice()
    };
    let os = if use_global {
        p.global_output_shapes.as_slice()
    } else {
        p.output_shapes.as_slice()
    };
    (ps, os)
}

/// Synthesizes a wire-valid `xla::HloModuleProtoWithConfig` byte vector for [`PJRT_Executable_OptimizedProgram`].
///
/// # Arguments
///
/// * `exec_opt` - Optional reference to the queried [`PJRT_Executable`].
#[allow(clippy::too_many_lines)]
pub(super) fn build_optimized_hlo_with_config_bytes(exec_opt: Option<&PJRT_Executable>) -> Vec<u8> {
    use libtpu_core::proto::{
        HloComputationProto, HloInstructionProto, HloModuleConfigProto, HloModuleProto,
        HloModuleProtoWithConfig, ProgramShapeProto, ProtoSchemaMessage as _, ShapeProto,
    };
    let default_f32_4 = libtpu_core::types::Shape {
        element_type: libtpu_core::types::ElementType::F32,
        dims: vec![4],
        dynamic_dims: vec![false],
        layout: libtpu_core::types::MemoryLayout::default_tpu_tiled(1),
    };
    let fallback_params = [default_f32_4.clone(), default_f32_4.clone()];
    let fallback_outs = [default_f32_4.clone()];
    let p_opt = exec_opt.map(|e| &e.inner.program);
    let mod_name = p_opt.map_or_else(|| String::from("tpu_optimized"), |p| p.name.clone());
    let src_bytes = p_opt.map_or_else(
        || b"module @tpu_optimized { stablehlo.add }".to_vec(),
        |p| p.source_bytes.clone(),
    );
    let (param_shapes, out_shapes) =
        select_hlo_proto_shapes(p_opt, &fallback_params, &fallback_outs);
    let param_shardings = p_opt.map_or_else(Vec::new, |p| p.parameter_shardings.clone());
    let out_shardings = p_opt.map_or(&[][..], |p| p.output_shardings.as_slice());
    let (n_rep, n_part) = p_opt.map_or((1_usize, 1_usize), |p| (p.num_replicas, p.num_partitions));

    let (mut insts, param_protos, param_names, operand_ids) =
        build_hlo_parameter_instructions(param_shapes, &param_shardings);
    let result_shape = if out_shapes.len() == 1 {
        core_shape_to_xla_proto(out_shapes.first().unwrap_or(&default_f32_4))
    } else {
        ShapeProto {
            element_type: libtpu_core::types::ElementType::Tuple.to_xla_primitive_type(),
            tuple_shapes: out_shapes.iter().map(core_shape_to_xla_proto).collect(),
            ..ShapeProto::default()
        }
    };
    let root_sharding = if out_shapes.len() > 1 {
        let leaves: Vec<libtpu_core::proto::OpShardingProto> = (0..out_shapes.len())
            .map(|idx| out_shardings.get(idx).cloned().unwrap_or_default())
            .collect();
        Some(libtpu_core::proto::OpShardingProto {
            r#type: 2,
            tuple_shardings: leaves,
            ..libtpu_core::proto::OpShardingProto::default()
        })
    } else {
        out_shardings.first().cloned()
    };
    let root_id = i64::try_from(param_shapes.len() + 1).unwrap_or(1);
    insts.push(HloInstructionProto {
        name: String::from("tpu_kernel_root"),
        opcode: String::from("custom-call"),
        shape: Some(result_shape.clone()),
        operand_ids,
        id: root_id,
        custom_call_target: String::from("tpu_llo_kernel"),
        backend_config: src_bytes,
        sharding: root_sharding.clone(),
        ..HloInstructionProto::default()
    });
    let prog_shape = ProgramShapeProto {
        parameters: param_protos,
        result: Some(result_shape),
        parameter_names: param_names,
    };
    let entry_comp = HloComputationProto {
        name: String::from("main"),
        instructions: insts,
        program_shape: Some(prog_shape.clone()),
        id: 1,
        root_id,
        execution_thread: String::from("main"),
        ..HloComputationProto::default()
    };
    let hlo_mod = HloModuleProto {
        name: mod_name,
        entry_computation_name: String::from("main"),
        entry_computation_id: 1,
        computations: vec![entry_comp],
        host_program_shape: Some(prog_shape.clone()),
        id: 1,
        spmd_output_sharding: root_sharding,
        spmd_parameters_shardings: param_shardings,
        ..HloModuleProto::default()
    };
    let cfg = HloModuleConfigProto {
        entry_computation_layout: Some(prog_shape),
        replica_count: i64::try_from(n_rep.max(1)).unwrap_or(1),
        num_partitions: i64::try_from(n_part.max(1)).unwrap_or(1),
        use_spmd_partitioning: n_part > 1,
        ..HloModuleConfigProto::default()
    };
    HloModuleProtoWithConfig {
        hlo_module: Some(hlo_mod),
        config: Some(cfg),
    }
    .encode_proto()
}

/// Populates [`crate::pjrt_types::PJRT_Executable_OptimizedProgram_Args`].
///
/// # Arguments
///
/// * `args` - Validated [`crate::pjrt_types::PJRT_Executable_OptimizedProgram_Args`] structure.
///
/// # Safety
///
/// `args` must be a valid [`crate::pjrt_types::PJRT_Executable_OptimizedProgram_Args`].
pub(super) unsafe fn handle_executable_optimized_program(
    args: &mut crate::pjrt_types::PJRT_Executable_OptimizedProgram_Args,
) -> Result<(), LibTpuError> {
    // SAFETY: `executable` is null or a valid `PJRT_Executable*`.
    let encoded = build_optimized_hlo_with_config_bytes(unsafe { args.executable.as_ref() });
    let src_bytes = encoded.as_slice();
    // SAFETY: `args.program` is null or a valid `PJRT_Program*`.
    if let Some(prog) = unsafe { args.program.as_mut() } {
        prog.format = c"hlo_with_config".as_ptr();
        prog.format_size = 15;
        if !prog.code.is_null() {
            if prog.code_size < src_bytes.len() {
                return Err(LibTpuError::InvalidArgument {
                    parameter: "program.code_size",
                    reason: format!(
                        "Provided buffer size {} is smaller than optimized program size {}",
                        prog.code_size,
                        src_bytes.len()
                    ),
                });
            }
            // SAFETY: `prog.code` was allocated by the caller with at least `src_bytes.len()` bytes.
            unsafe {
                ptr::copy_nonoverlapping(
                    src_bytes.as_ptr(),
                    prog.code.cast_mut().cast::<u8>(),
                    src_bytes.len(),
                );
            }
        }
        prog.code_size = src_bytes.len();
    }
    Ok(())
}

/// Queries the optimized HLO program of a `PJRT_Executable` (`PJRT_Executable_OptimizedProgram`).
///
/// # Arguments
///
/// * `raw_args` - Pointer to [`crate::pjrt_types::PJRT_Executable_OptimizedProgram_Args`].
///
/// # Safety
///
/// `raw_args` must be null or a valid pointer to [`crate::pjrt_types::PJRT_Executable_OptimizedProgram_Args`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PJRT_Executable_OptimizedProgram(
    raw_args: *mut std::ffi::c_void,
) -> *mut PJRT_Error {
    // SAFETY: Validated by `dispatch_typed_pjrt_args`.
    unsafe {
        dispatch_typed_pjrt_args::<crate::pjrt_types::PJRT_Executable_OptimizedProgram_Args>(
            raw_args,
            handle_executable_optimized_program,
        )
    }
}

/// Populates [`crate::pjrt_types::PJRT_Executable_Serialize_Args`].
///
/// # Arguments
///
/// * `args` - Validated [`crate::pjrt_types::PJRT_Executable_Serialize_Args`] structure.
///
/// # Safety
///
/// `args` must be a valid [`crate::pjrt_types::PJRT_Executable_Serialize_Args`].
pub(super) unsafe fn handle_executable_serialize(
    args: &mut crate::pjrt_types::PJRT_Executable_Serialize_Args,
) -> Result<(), LibTpuError> {
    // SAFETY: `executable` is null or a valid `PJRT_Executable*`.
    let ser_bytes = unsafe { args.executable.as_ref() }
        .map_or_else(|| b"TPU_EXEC".to_vec(), |e| e.inner.program.serialize());
    let (ptr, len, holder) = crate::box_serialized_artifact(ser_bytes);
    args.serialized_bytes = ptr;
    args.serialized_bytes_size = len;
    args.serialized_executable = holder.cast();
    args.serialized_executable_deleter = Some(crate::pjrt_serialized_artifact_deleter);
    Ok(())
}

/// Serializes a `PJRT_Executable` (`PJRT_Executable_Serialize`).
///
/// # Arguments
///
/// * `raw_args` - Pointer to [`crate::pjrt_types::PJRT_Executable_Serialize_Args`].
///
/// # Safety
///
/// `raw_args` must be null or a valid pointer to [`crate::pjrt_types::PJRT_Executable_Serialize_Args`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PJRT_Executable_Serialize(
    raw_args: *mut std::ffi::c_void,
) -> *mut PJRT_Error {
    // SAFETY: Validated by `dispatch_typed_pjrt_args`.
    unsafe {
        dispatch_typed_pjrt_args::<crate::pjrt_types::PJRT_Executable_Serialize_Args>(
            raw_args,
            handle_executable_serialize,
        )
    }
}

/// Populates [`crate::pjrt_types::PJRT_LoadedExecutable_GetExecutable_Args`].
///
/// # Arguments
///
/// * `args` - Validated [`crate::pjrt_types::PJRT_LoadedExecutable_GetExecutable_Args`] structure.
///
/// # Safety
///
/// `args` must be a valid [`crate::pjrt_types::PJRT_LoadedExecutable_GetExecutable_Args`].
pub(super) unsafe fn handle_loaded_executable_get_executable(
    args: &mut crate::pjrt_types::PJRT_LoadedExecutable_GetExecutable_Args,
) -> Result<(), LibTpuError> {
    // SAFETY: `loaded_executable` is null or a valid `PJRT_LoadedExecutable*`.
    let le_opt = unsafe { args.loaded_executable.as_ref() };
    args.executable = le_opt.map_or(ptr::null_mut(), |le| le.executable_ptr);
    Ok(())
}

/// Queries the underlying `PJRT_Executable` (`PJRT_LoadedExecutable_GetExecutable`).
///
/// # Arguments
///
/// * `raw_args` - Pointer to [`crate::pjrt_types::PJRT_LoadedExecutable_GetExecutable_Args`].
///
/// # Safety
///
/// `raw_args` must be null or a valid pointer to [`crate::pjrt_types::PJRT_LoadedExecutable_GetExecutable_Args`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PJRT_LoadedExecutable_GetExecutable(
    raw_args: *mut std::ffi::c_void,
) -> *mut PJRT_Error {
    // SAFETY: Validated by `dispatch_typed_pjrt_args`.
    unsafe {
        dispatch_typed_pjrt_args::<crate::pjrt_types::PJRT_LoadedExecutable_GetExecutable_Args>(
            raw_args,
            handle_loaded_executable_get_executable,
        )
    }
}

/// Populates [`crate::pjrt_types::PJRT_LoadedExecutable_AddressableDevices_Args`].
///
/// # Arguments
///
/// * `args` - Validated [`crate::pjrt_types::PJRT_LoadedExecutable_AddressableDevices_Args`] structure.
///
/// # Safety
///
/// `args` must be a valid [`crate::pjrt_types::PJRT_LoadedExecutable_AddressableDevices_Args`].
pub(super) unsafe fn handle_loaded_executable_addressable_devices(
    args: &mut crate::pjrt_types::PJRT_LoadedExecutable_AddressableDevices_Args,
) -> Result<(), LibTpuError> {
    // SAFETY: `executable` is null or a valid `PJRT_LoadedExecutable*`.
    let (ptr, len) = unsafe { args.executable.as_ref() }.map_or((ptr::null(), 0), |le| {
        (le.device_ptrs.as_ptr(), le.inner.addressable_devices.len())
    });
    args.addressable_devices = ptr;
    args.num_addressable_devices = len;
    Ok(())
}

/// Queries addressable devices of a `PJRT_LoadedExecutable` (`PJRT_LoadedExecutable_AddressableDevices`).
///
/// # Arguments
///
/// * `raw_args` - Pointer to [`crate::pjrt_types::PJRT_LoadedExecutable_AddressableDevices_Args`].
///
/// # Safety
///
/// `raw_args` must be null or a valid pointer to [`crate::pjrt_types::PJRT_LoadedExecutable_AddressableDevices_Args`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PJRT_LoadedExecutable_AddressableDevices(
    raw_args: *mut std::ffi::c_void,
) -> *mut PJRT_Error {
    // SAFETY: Validated by `dispatch_typed_pjrt_args`.
    unsafe {
        dispatch_typed_pjrt_args::<crate::pjrt_types::PJRT_LoadedExecutable_AddressableDevices_Args>(
            raw_args,
            handle_loaded_executable_addressable_devices,
        )
    }
}

/// Populates [`crate::pjrt_types::PJRT_LoadedExecutable_Delete_Args`].
///
/// # Arguments
///
/// * `args` - Validated [`crate::pjrt_types::PJRT_LoadedExecutable_Delete_Args`] structure.
///
/// # Safety
///
/// `args` must be a valid [`crate::pjrt_types::PJRT_LoadedExecutable_Delete_Args`].
pub(super) unsafe fn handle_loaded_executable_delete(
    args: &mut crate::pjrt_types::PJRT_LoadedExecutable_Delete_Args,
) -> Result<(), LibTpuError> {
    // SAFETY: `executable` is null or a valid `PJRT_LoadedExecutable*`.
    if let Some(le) = unsafe { args.executable.as_ref() } {
        le.inner.delete();
    }
    Ok(())
}

/// Deletes device resources of a `PJRT_LoadedExecutable` (`PJRT_LoadedExecutable_Delete`).
///
/// # Arguments
///
/// * `raw_args` - Pointer to [`crate::pjrt_types::PJRT_LoadedExecutable_Delete_Args`].
///
/// # Safety
///
/// `raw_args` must be null or a valid pointer to [`crate::pjrt_types::PJRT_LoadedExecutable_Delete_Args`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PJRT_LoadedExecutable_Delete(
    raw_args: *mut std::ffi::c_void,
) -> *mut PJRT_Error {
    // SAFETY: Validated by `dispatch_typed_pjrt_args`.
    unsafe {
        dispatch_typed_pjrt_args::<crate::pjrt_types::PJRT_LoadedExecutable_Delete_Args>(
            raw_args,
            handle_loaded_executable_delete,
        )
    }
}

/// Populates [`crate::pjrt_types::PJRT_LoadedExecutable_IsDeleted_Args`].
///
/// # Arguments
///
/// * `args` - Validated [`crate::pjrt_types::PJRT_LoadedExecutable_IsDeleted_Args`] structure.
///
/// # Safety
///
/// `args` must be a valid [`crate::pjrt_types::PJRT_LoadedExecutable_IsDeleted_Args`].
pub(super) unsafe fn handle_loaded_executable_is_deleted(
    args: &mut crate::pjrt_types::PJRT_LoadedExecutable_IsDeleted_Args,
) -> Result<(), LibTpuError> {
    // SAFETY: `executable` is null or a valid `PJRT_LoadedExecutable*`.
    let le_opt = unsafe { args.executable.as_ref() };
    args.is_deleted = le_opt.is_some_and(|le| le.inner.is_deleted());
    Ok(())
}

/// Checks whether a `PJRT_LoadedExecutable` has been deleted (`PJRT_LoadedExecutable_IsDeleted`).
///
/// # Arguments
///
/// * `raw_args` - Pointer to [`crate::pjrt_types::PJRT_LoadedExecutable_IsDeleted_Args`].
///
/// # Safety
///
/// `raw_args` must be null or a valid pointer to [`crate::pjrt_types::PJRT_LoadedExecutable_IsDeleted_Args`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PJRT_LoadedExecutable_IsDeleted(
    raw_args: *mut std::ffi::c_void,
) -> *mut PJRT_Error {
    // SAFETY: Validated by `dispatch_typed_pjrt_args`.
    unsafe {
        dispatch_typed_pjrt_args::<crate::pjrt_types::PJRT_LoadedExecutable_IsDeleted_Args>(
            raw_args,
            handle_loaded_executable_is_deleted,
        )
    }
}

/// Strongly-typed handler for [`PJRT_Executable_DeserializeAndLoad`].
///
/// # Arguments
///
/// * `args` - Validated [`crate::pjrt_types::PJRT_Executable_DeserializeAndLoad_Args`] structure.
///
/// # Safety
///
/// `args` must be a valid [`crate::pjrt_types::PJRT_Executable_DeserializeAndLoad_Args`].
pub(super) unsafe fn handle_executable_deserialize_and_load(
    args: &mut crate::pjrt_types::PJRT_Executable_DeserializeAndLoad_Args,
) -> Result<(), LibTpuError> {
    // SAFETY: `args.client` is null or a valid `PJRT_Client*`.
    if let Some(client) = unsafe { args.client.as_ref() } {
        let loaded_inner = if !args.serialized_executable.is_null() {
            // SAFETY: `serialized_executable` has `serialized_executable_size` bytes.
            let slice = unsafe {
                std::slice::from_raw_parts(
                    args.serialized_executable.cast::<u8>(),
                    args.serialized_executable_size,
                )
            };
            client.inner.deserialize_and_load(slice)?
        } else {
            client
                .inner
                .compile_and_load("mlir", b"module @deser { stablehlo.add }", b"")?
        };
        let exec_dev_ptrs = client
            .addressable_device_ptrs
            .iter()
            .copied()
            .take(loaded_inner.addressable_devices.len().max(1))
            .collect();
        let exec_ptr = Box::into_raw(Box::new(PJRT_Executable::new(
            loaded_inner.executable.clone(),
        )));
        args.loaded_executable = Box::into_raw(Box::new(PJRT_LoadedExecutable::new(
            loaded_inner,
            exec_ptr,
            exec_dev_ptrs,
        )));
    } else {
        args.loaded_executable = ptr::null_mut();
    }
    Ok(())
}

/// Deserializes and loads a serialized executable (`PJRT_Executable_DeserializeAndLoad`).
///
/// # Arguments
///
/// * `raw_args` - Pointer to [`crate::pjrt_types::PJRT_Executable_DeserializeAndLoad_Args`].
///
/// # Safety
///
/// `raw_args` must be null or a valid pointer to [`crate::pjrt_types::PJRT_Executable_DeserializeAndLoad_Args`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PJRT_Executable_DeserializeAndLoad(
    raw_args: *mut std::ffi::c_void,
) -> *mut PJRT_Error {
    // SAFETY: Validated by `dispatch_typed_pjrt_args`.
    unsafe {
        dispatch_typed_pjrt_args::<crate::pjrt_types::PJRT_Executable_DeserializeAndLoad_Args>(
            raw_args,
            handle_executable_deserialize_and_load,
        )
    }
}

/// Populates [`crate::pjrt_types::PJRT_LoadedExecutable_Fingerprint_Args`].
///
/// # Arguments
///
/// * `args` - Validated [`crate::pjrt_types::PJRT_LoadedExecutable_Fingerprint_Args`] structure.
///
/// # Safety
///
/// `args` must be a valid [`crate::pjrt_types::PJRT_LoadedExecutable_Fingerprint_Args`].
pub(super) unsafe fn handle_loaded_executable_fingerprint(
    args: &mut crate::pjrt_types::PJRT_LoadedExecutable_Fingerprint_Args,
) -> Result<(), LibTpuError> {
    // SAFETY: `executable` is null or a valid `PJRT_LoadedExecutable*`.
    let le_opt = unsafe { args.executable.as_ref() };
    let (ptr, len) = le_opt.map_or((c"0000000000000000".as_ptr(), 16), |le| {
        (
            le.inner
                .executable
                .program
                .fingerprint
                .as_ptr()
                .cast::<c_char>(),
            le.inner.executable.program.fingerprint.len(),
        )
    });
    args.executable_fingerprint = ptr;
    args.executable_fingerprint_size = len;
    Ok(())
}

/// Queries the fingerprint of a `PJRT_LoadedExecutable` (`PJRT_LoadedExecutable_Fingerprint`).
///
/// # Arguments
///
/// * `raw_args` - Pointer to [`crate::pjrt_types::PJRT_LoadedExecutable_Fingerprint_Args`].
///
/// # Safety
///
/// `raw_args` must be null or a valid pointer to [`crate::pjrt_types::PJRT_LoadedExecutable_Fingerprint_Args`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PJRT_LoadedExecutable_Fingerprint(
    raw_args: *mut std::ffi::c_void,
) -> *mut PJRT_Error {
    // SAFETY: Validated by `dispatch_typed_pjrt_args`.
    unsafe {
        dispatch_typed_pjrt_args::<crate::pjrt_types::PJRT_LoadedExecutable_Fingerprint_Args>(
            raw_args,
            handle_loaded_executable_fingerprint,
        )
    }
}

/// Populates [`crate::pjrt_types::PJRT_Compile_Args`].
///
/// # Arguments
///
/// * `args` - Validated [`crate::pjrt_types::PJRT_Compile_Args`] structure.
///
/// # Safety
///
/// `args` must be a valid [`crate::pjrt_types::PJRT_Compile_Args`].
pub(super) unsafe fn handle_pjrt_compile(
    args: &mut crate::pjrt_types::PJRT_Compile_Args,
) -> Result<(), LibTpuError> {
    // SAFETY: `program` is null or a valid `PJRT_Program*`.
    let (fmt_str, code_slice): (&str, &[u8]) = unsafe { args.program.as_ref() }.map_or(
        (
            "mlir",
            b"module @aot { stablehlo.add tensor<4xf32> }" as &[u8],
        ),
        |p| {
            let f = if !p.format.is_null() {
                // SAFETY: `p.format` has `p.format_size` bytes.
                std::str::from_utf8(unsafe {
                    std::slice::from_raw_parts(p.format.cast::<u8>(), p.format_size)
                })
                .unwrap_or("mlir")
            } else {
                "mlir"
            };
            let c = if !p.code.is_null() {
                // SAFETY: `p.code` has `p.code_size` bytes.
                unsafe { std::slice::from_raw_parts(p.code.cast::<u8>(), p.code_size) }
            } else {
                b"module @aot { stablehlo.add tensor<4xf32> }"
            };
            (f, c)
        },
    );
    let opts_slice: &[u8] = if !args.compile_options.is_null() {
        // SAFETY: `args.compile_options` has `args.compile_options_size` bytes.
        unsafe {
            std::slice::from_raw_parts(args.compile_options.cast::<u8>(), args.compile_options_size)
        }
    } else {
        b""
    };
    // SAFETY: `args.topology` is null or a valid `PJRT_TopologyDescription*`.
    let topo_gen = unsafe { args.topology.as_ref() }.map(|t| t.inner.spec.generation);
    let mut prog =
        libtpu_core::compiler::CompiledProgram::compile(fmt_str, code_slice, opts_slice)?;
    if prog.mosaic_metadata.compilation_target.is_empty()
        && let Some(g) = topo_gen
    {
        prog.mosaic_metadata.compilation_target = String::from(g.short_name());
    }
    args.executable = Box::into_raw(Box::new(PJRT_Executable::new(
        libtpu_core::pjrt::PjrtCoreExecutable::new(prog),
    )));
    Ok(())
}

/// Performs ahead-of-time compilation against a topology (`PJRT_Compile`).
///
/// # Arguments
///
/// * `raw_args` - Pointer to [`crate::pjrt_types::PJRT_Compile_Args`].
///
/// # Safety
///
/// `raw_args` must be null or a valid pointer to [`crate::pjrt_types::PJRT_Compile_Args`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PJRT_Compile(raw_args: *mut std::ffi::c_void) -> *mut PJRT_Error {
    // SAFETY: Validated by `dispatch_typed_pjrt_args`.
    unsafe {
        dispatch_typed_pjrt_args::<crate::pjrt_types::PJRT_Compile_Args>(
            raw_args,
            handle_pjrt_compile,
        )
    }
}

/// Populates [`crate::pjrt_types::PJRT_Executable_OutputElementTypes_Args`].
///
/// # Arguments
///
/// * `args` - Validated [`crate::pjrt_types::PJRT_Executable_OutputElementTypes_Args`] structure.
///
/// # Safety
///
/// `args` must be a valid [`crate::pjrt_types::PJRT_Executable_OutputElementTypes_Args`].
pub(super) unsafe fn handle_executable_output_element_types(
    args: &mut crate::pjrt_types::PJRT_Executable_OutputElementTypes_Args,
) -> Result<(), LibTpuError> {
    // SAFETY: `executable` is null or a valid `PJRT_Executable*`.
    let (ptr, len) = unsafe { args.executable.as_ref() }.map_or(
        (
            DEFAULT_OUTPUT_ELEMENT_TYPES.as_ptr(),
            DEFAULT_OUTPUT_ELEMENT_TYPES.len(),
        ),
        |e| {
            (
                e.output_element_types.as_ptr(),
                e.output_element_types.len(),
            )
        },
    );
    args.output_types = ptr;
    args.num_output_types = len;
    Ok(())
}

/// Queries output element types of a `PJRT_Executable` (`PJRT_Executable_OutputElementTypes`).
///
/// # Arguments
///
/// * `raw_args` - Pointer to [`crate::pjrt_types::PJRT_Executable_OutputElementTypes_Args`].
///
/// # Safety
///
/// `raw_args` must be null or a valid pointer to [`crate::pjrt_types::PJRT_Executable_OutputElementTypes_Args`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PJRT_Executable_OutputElementTypes(
    raw_args: *mut std::ffi::c_void,
) -> *mut PJRT_Error {
    // SAFETY: Validated by `dispatch_typed_pjrt_args`.
    unsafe {
        dispatch_typed_pjrt_args::<crate::pjrt_types::PJRT_Executable_OutputElementTypes_Args>(
            raw_args,
            handle_executable_output_element_types,
        )
    }
}

/// Populates [`crate::pjrt_types::PJRT_Executable_OutputDimensions_Args`].
///
/// # Arguments
///
/// * `args` - Validated [`crate::pjrt_types::PJRT_Executable_OutputDimensions_Args`] structure.
///
/// # Safety
///
/// `args` must be a valid [`crate::pjrt_types::PJRT_Executable_OutputDimensions_Args`].
pub(super) unsafe fn handle_executable_output_dimensions(
    args: &mut crate::pjrt_types::PJRT_Executable_OutputDimensions_Args,
) -> Result<(), LibTpuError> {
    // SAFETY: `executable` is null or a valid `PJRT_Executable*`.
    let (dims_ptr, sizes_ptr, len) = unsafe { args.executable.as_ref() }.map_or(
        (
            DEFAULT_OUTPUT_DIMS.as_ptr(),
            DEFAULT_OUTPUT_DIM_SIZES.as_ptr(),
            DEFAULT_OUTPUT_DIM_SIZES.len(),
        ),
        |e| {
            (
                e.output_dims_flat.as_ptr(),
                e.output_dim_sizes.as_ptr(),
                e.output_dim_sizes.len(),
            )
        },
    );
    args.dims = dims_ptr;
    args.dim_sizes = sizes_ptr;
    args.num_outputs = len;
    Ok(())
}

/// Queries output dimensions of a `PJRT_Executable` (`PJRT_Executable_OutputDimensions`).
///
/// # Arguments
///
/// * `raw_args` - Pointer to [`crate::pjrt_types::PJRT_Executable_OutputDimensions_Args`].
///
/// # Safety
///
/// `raw_args` must be null or a valid pointer to [`crate::pjrt_types::PJRT_Executable_OutputDimensions_Args`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PJRT_Executable_OutputDimensions(
    raw_args: *mut std::ffi::c_void,
) -> *mut PJRT_Error {
    // SAFETY: Validated by `dispatch_typed_pjrt_args`.
    unsafe {
        dispatch_typed_pjrt_args::<crate::pjrt_types::PJRT_Executable_OutputDimensions_Args>(
            raw_args,
            handle_executable_output_dimensions,
        )
    }
}

/// Populates [`crate::pjrt_types::PJRT_Executable_Fingerprint_Args`].
///
/// # Arguments
///
/// * `args` - Validated [`crate::pjrt_types::PJRT_Executable_Fingerprint_Args`] structure.
///
/// # Safety
///
/// `args` must be a valid [`crate::pjrt_types::PJRT_Executable_Fingerprint_Args`].
pub(super) unsafe fn handle_executable_fingerprint(
    args: &mut crate::pjrt_types::PJRT_Executable_Fingerprint_Args,
) -> Result<(), LibTpuError> {
    // SAFETY: `executable` is null or a valid `PJRT_Executable*`.
    let exec_opt = unsafe { args.executable.as_ref() };
    let (ptr, len) = exec_opt.map_or((c"0000000000000000".as_ptr(), 16), |e| {
        (
            e.inner.program.fingerprint.as_ptr().cast::<c_char>(),
            e.inner.program.fingerprint.len(),
        )
    });
    args.executable_fingerprint = ptr;
    args.executable_fingerprint_size = len;
    Ok(())
}

/// Queries the fingerprint of a `PJRT_Executable` (`PJRT_Executable_Fingerprint`).
///
/// # Arguments
///
/// * `raw_args` - Pointer to [`crate::pjrt_types::PJRT_Executable_Fingerprint_Args`].
///
/// # Safety
///
/// `raw_args` must be null or a valid pointer to [`crate::pjrt_types::PJRT_Executable_Fingerprint_Args`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PJRT_Executable_Fingerprint(
    raw_args: *mut std::ffi::c_void,
) -> *mut PJRT_Error {
    // SAFETY: Validated by `dispatch_typed_pjrt_args`.
    unsafe {
        dispatch_typed_pjrt_args::<crate::pjrt_types::PJRT_Executable_Fingerprint_Args>(
            raw_args,
            handle_executable_fingerprint,
        )
    }
}

/// Populates [`crate::pjrt_types::PJRT_Executable_GetCompiledMemoryStats_Args`].
///
/// # Arguments
///
/// * `args` - Validated [`crate::pjrt_types::PJRT_Executable_GetCompiledMemoryStats_Args`] structure.
///
/// # Safety
///
/// `args` must be a valid [`crate::pjrt_types::PJRT_Executable_GetCompiledMemoryStats_Args`].
pub(super) unsafe fn handle_executable_get_compiled_memory_stats(
    args: &mut crate::pjrt_types::PJRT_Executable_GetCompiledMemoryStats_Args,
) -> Result<(), LibTpuError> {
    // SAFETY: `executable` is null or a valid `PJRT_Executable*`.
    let exec_opt = unsafe { args.executable.as_ref() };
    let (gen_sz, arg_sz, out_sz, alias_sz, temp_sz) = exec_opt.map_or((256, 64, 64, 0, 128), |e| {
        let ms = &e.inner.program.memory_stats;
        (
            ms.generated_code_size_in_bytes,
            ms.argument_size_in_bytes,
            ms.output_size_in_bytes,
            ms.alias_size_in_bytes,
            ms.temp_size_in_bytes,
        )
    });
    args.generated_code_size_in_bytes = gen_sz;
    args.argument_size_in_bytes = arg_sz;
    args.output_size_in_bytes = out_sz;
    args.alias_size_in_bytes = alias_sz;
    args.temp_size_in_bytes = temp_sz;
    args.host_generated_code_size_in_bytes = 0;
    args.host_argument_size_in_bytes = 0;
    args.host_output_size_in_bytes = 0;
    args.host_alias_size_in_bytes = 0;
    args.host_temp_size_in_bytes = 0;
    args.peak_memory_in_bytes = gen_sz + arg_sz + out_sz + temp_sz;
    Ok(())
}

/// Queries compiled memory statistics of a `PJRT_Executable` (`PJRT_Executable_GetCompiledMemoryStats`).
///
/// # Arguments
///
/// * `raw_args` - Pointer to [`crate::pjrt_types::PJRT_Executable_GetCompiledMemoryStats_Args`].
///
/// # Safety
///
/// `raw_args` must be null or a valid pointer to [`crate::pjrt_types::PJRT_Executable_GetCompiledMemoryStats_Args`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PJRT_Executable_GetCompiledMemoryStats(
    raw_args: *mut std::ffi::c_void,
) -> *mut PJRT_Error {
    // SAFETY: Validated by `dispatch_typed_pjrt_args`.
    unsafe {
        dispatch_typed_pjrt_args::<crate::pjrt_types::PJRT_Executable_GetCompiledMemoryStats_Args>(
            raw_args,
            handle_executable_get_compiled_memory_stats,
        )
    }
}

/// Populates [`crate::pjrt_types::PJRT_LoadedExecutable_GetDeviceAssignment_Args`].
///
/// # Arguments
///
/// * `args` - Validated [`crate::pjrt_types::PJRT_LoadedExecutable_GetDeviceAssignment_Args`] structure.
///
/// # Safety
///
/// `args` must be a valid [`crate::pjrt_types::PJRT_LoadedExecutable_GetDeviceAssignment_Args`].
pub(super) unsafe fn handle_loaded_executable_get_device_assignment(
    args: &mut crate::pjrt_types::PJRT_LoadedExecutable_GetDeviceAssignment_Args,
) -> Result<(), LibTpuError> {
    use libtpu_core::proto::ProtoSchemaMessage as _;
    // SAFETY: `executable` is null or a valid `PJRT_LoadedExecutable*`.
    let da_bytes = unsafe { args.executable.as_ref() }.map_or_else(
        || {
            libtpu_core::proto::DeviceAssignmentProto {
                replica_count: 1,
                computation_count: 1,
                computation_devices: vec![libtpu_core::proto::ComputationDeviceProto {
                    replica_device_ids: vec![0],
                }],
            }
            .encode_proto()
        },
        |le| {
            let num_replicas = le.inner.executable.program.num_replicas.max(1);
            let num_partitions = le.inner.executable.program.num_partitions.max(1);
            let mut computation_devices = Vec::with_capacity(num_partitions);
            for p in 0..num_partitions {
                let mut replica_device_ids = Vec::with_capacity(num_replicas);
                for r in 0..num_replicas {
                    let fallback_id = i64::try_from(p).unwrap_or(0);
                    let dev_id = le
                        .inner
                        .addressable_devices
                        .get(r * num_partitions + p)
                        .map_or(fallback_id, |d| i64::from(d.0));
                    replica_device_ids.push(dev_id);
                }
                computation_devices
                    .push(libtpu_core::proto::ComputationDeviceProto { replica_device_ids });
            }
            libtpu_core::proto::DeviceAssignmentProto {
                replica_count: i32::try_from(num_replicas).unwrap_or(1),
                computation_count: i32::try_from(num_partitions).unwrap_or(1),
                computation_devices,
            }
            .encode_proto()
        },
    );
    let (ptr, len, holder) = crate::box_serialized_artifact(da_bytes);
    args.serialized_bytes = ptr;
    args.serialized_bytes_size = len;
    args.serialized_device_assignment = holder.cast();
    args.serialized_device_assignment_deleter = Some(crate::pjrt_serialized_artifact_deleter);
    Ok(())
}

/// Serializes the `DeviceAssignmentProto` of a loaded executable (`PJRT_LoadedExecutable_GetDeviceAssignment`).
///
/// # Arguments
///
/// * `raw_args` - Pointer to [`crate::pjrt_types::PJRT_LoadedExecutable_GetDeviceAssignment_Args`].
///
/// # Safety
///
/// `raw_args` must be null or a valid pointer to [`crate::pjrt_types::PJRT_LoadedExecutable_GetDeviceAssignment_Args`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PJRT_LoadedExecutable_GetDeviceAssignment(
    raw_args: *mut std::ffi::c_void,
) -> *mut PJRT_Error {
    // SAFETY: Validated by `dispatch_typed_pjrt_args`.
    unsafe {
        dispatch_typed_pjrt_args::<crate::pjrt_types::PJRT_LoadedExecutable_GetDeviceAssignment_Args>(
            raw_args,
            handle_loaded_executable_get_device_assignment,
        )
    }
}

/// Populates [`crate::pjrt_types::PJRT_Executable_GetCompileOptions_Args`].
///
/// # Arguments
///
/// * `args` - Validated [`crate::pjrt_types::PJRT_Executable_GetCompileOptions_Args`] structure.
///
/// # Safety
///
/// `args` must be a valid [`crate::pjrt_types::PJRT_Executable_GetCompileOptions_Args`].
pub(super) unsafe fn handle_executable_get_compile_options(
    args: &mut crate::pjrt_types::PJRT_Executable_GetCompileOptions_Args,
) -> Result<(), LibTpuError> {
    use libtpu_core::proto::ProtoSchemaMessage as _;
    // SAFETY: `executable` is null or a valid `PJRT_Executable*`.
    let co_bytes = unsafe { args.executable.as_ref() }.map_or_else(
        || {
            libtpu_core::proto::CompileOptionsProto {
                argument_layouts: Vec::new(),
                parameter_is_tupled_arguments: false,
                executable_build_options: Some(libtpu_core::proto::ExecutableBuildOptionsProto {
                    device_ordinal: 0,
                    num_replicas: 1,
                    num_partitions: 1,
                    use_spmd_partitioning: true,
                    result_layout: None,
                    ..libtpu_core::proto::ExecutableBuildOptionsProto::default()
                }),
                compile_portable_executable: false,
                env_option_overrides: std::collections::BTreeMap::new(),
                profile_version: 1,
                serialized_multi_slice_config: Vec::new(),
                ..libtpu_core::proto::CompileOptionsProto::default()
            }
            .encode_proto()
        },
        |e| e.inner.program.compile_options_bytes.clone(),
    );
    let (ptr, len, holder) = crate::box_serialized_artifact(co_bytes);
    args.serialized_bytes = ptr;
    args.serialized_bytes_size = len;
    args.serialized_compile_options = holder.cast();
    args.serialized_compile_options_deleter = Some(crate::pjrt_serialized_artifact_deleter);
    Ok(())
}

/// Serializes the `CompileOptionsProto` of a `PJRT_Executable` (`PJRT_Executable_GetCompileOptions`).
///
/// # Arguments
///
/// * `raw_args` - Pointer to [`crate::pjrt_types::PJRT_Executable_GetCompileOptions_Args`].
///
/// # Safety
///
/// `raw_args` must be null or a valid pointer to [`crate::pjrt_types::PJRT_Executable_GetCompileOptions_Args`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PJRT_Executable_GetCompileOptions(
    raw_args: *mut std::ffi::c_void,
) -> *mut PJRT_Error {
    // SAFETY: Validated by `dispatch_typed_pjrt_args`.
    unsafe {
        dispatch_typed_pjrt_args::<crate::pjrt_types::PJRT_Executable_GetCompileOptions_Args>(
            raw_args,
            handle_executable_get_compile_options,
        )
    }
}

/// Populates [`crate::pjrt_types::PJRT_LoadedExecutable_AddressableDeviceLogicalIds_Args`].
///
/// # Arguments
///
/// * `args` - Validated [`crate::pjrt_types::PJRT_LoadedExecutable_AddressableDeviceLogicalIds_Args`] structure.
///
/// # Safety
///
/// `args` must be a valid [`crate::pjrt_types::PJRT_LoadedExecutable_AddressableDeviceLogicalIds_Args`].
pub(super) unsafe fn handle_loaded_executable_logical_ids(
    args: &mut crate::pjrt_types::PJRT_LoadedExecutable_AddressableDeviceLogicalIds_Args,
) -> Result<(), LibTpuError> {
    // SAFETY: `executable` is null or a valid `PJRT_LoadedExecutable*`.
    let (ptr, len) = unsafe { args.executable.as_ref() }.map_or(
        (
            GLOBAL_LOGICAL_DEVICE_IDS.as_ptr(),
            GLOBAL_LOGICAL_DEVICE_IDS.len(),
        ),
        |le| (le.logical_device_ids.as_ptr(), le.logical_device_ids.len()),
    );
    args.addressable_device_logical_ids = ptr;
    args.num_addressable_device_logical_ids = len;
    Ok(())
}

/// Queries logical replica/partition IDs of addressable devices (`PJRT_LoadedExecutable_AddressableDeviceLogicalIds`).
///
/// # Arguments
///
/// * `raw_args` - Pointer to [`crate::pjrt_types::PJRT_LoadedExecutable_AddressableDeviceLogicalIds_Args`].
///
/// # Safety
///
/// `raw_args` must be null or a valid pointer to [`crate::pjrt_types::PJRT_LoadedExecutable_AddressableDeviceLogicalIds_Args`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PJRT_LoadedExecutable_AddressableDeviceLogicalIds(
    raw_args: *mut std::ffi::c_void,
) -> *mut PJRT_Error {
    // SAFETY: Validated by `dispatch_typed_pjrt_args`.
    unsafe {
        dispatch_typed_pjrt_args::<
            crate::pjrt_types::PJRT_LoadedExecutable_AddressableDeviceLogicalIds_Args,
        >(raw_args, handle_loaded_executable_logical_ids)
    }
}

/// Populates [`crate::pjrt_types::PJRT_Executable_ParameterMemoryKinds_Args`].
///
/// # Arguments
///
/// * `args` - Validated [`crate::pjrt_types::PJRT_Executable_ParameterMemoryKinds_Args`] structure.
///
/// # Safety
///
/// `args` must be a valid [`crate::pjrt_types::PJRT_Executable_ParameterMemoryKinds_Args`].
pub(super) unsafe fn handle_executable_parameter_memory_kinds(
    args: &mut crate::pjrt_types::PJRT_Executable_ParameterMemoryKinds_Args,
) -> Result<(), LibTpuError> {
    // SAFETY: `executable` is null or a valid `PJRT_Executable*`.
    let (num, ptrs, sizes) = unsafe { args.executable.as_ref() }.map_or(
        (
            1,
            DEFAULT_MEMORY_KIND_PTRS.0.as_ptr(),
            DEFAULT_MEMORY_KIND_SIZES.as_ptr(),
        ),
        |e| {
            (
                e.param_memory_kind_ptrs.len(),
                e.param_memory_kind_ptrs.as_ptr(),
                e.param_memory_kind_sizes.as_ptr(),
            )
        },
    );
    args.num_parameters = num;
    args.memory_kinds = ptrs;
    args.memory_kind_sizes = sizes;
    Ok(())
}

/// Queries input parameter memory kinds of a `PJRT_Executable` (`PJRT_Executable_ParameterMemoryKinds`).
///
/// # Arguments
///
/// * `raw_args` - Pointer to [`crate::pjrt_types::PJRT_Executable_ParameterMemoryKinds_Args`].
///
/// # Safety
///
/// `raw_args` must be null or a valid pointer to [`crate::pjrt_types::PJRT_Executable_ParameterMemoryKinds_Args`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PJRT_Executable_ParameterMemoryKinds(
    raw_args: *mut std::ffi::c_void,
) -> *mut PJRT_Error {
    // SAFETY: Validated by `dispatch_typed_pjrt_args`.
    unsafe {
        dispatch_typed_pjrt_args::<crate::pjrt_types::PJRT_Executable_ParameterMemoryKinds_Args>(
            raw_args,
            handle_executable_parameter_memory_kinds,
        )
    }
}
