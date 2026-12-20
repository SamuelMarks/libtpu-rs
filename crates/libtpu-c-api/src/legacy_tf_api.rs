//! Legacy TensorFlow TPU C API entrypoints.
//!
//! Exports `TfTpu_*`, `TpuTopology_*`, `TpuProfiler_*`, `TpuEmbeddingEngine_*`, and `TpuDriver_*`.

/// Low-level `TpuDriver_*` C API and 28-slot `TpuDriverFn` vtable entrypoints.
pub mod driver;
/// Legacy TensorFlow TPU embedding engine (`TpuEmbeddingEngine*`) C API entrypoints.
pub mod embedding;
/// Legacy TensorFlow TPU profiler (`TpuProfiler_*`) C API entrypoints.
pub mod profiler;
/// Legacy TensorFlow TPU runtime, status, and compilation C API entrypoints.
pub mod runtime;
/// Legacy TensorFlow TPU topology and mesh state C API entrypoints.
pub mod topology;

use super::*;

pub use driver::*;
pub use embedding::*;
pub use profiler::*;
pub use runtime::*;
pub use topology::*;

#[cfg(test)]
#[allow(
    clippy::cognitive_complexity,
    clippy::too_many_lines,
    clippy::similar_names,
    clippy::float_cmp
)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use super::*;

    #[test]
    fn test_legacy_tf_and_tpu_driver_api_lifecycle() {
        // SAFETY: Testing all legacy TensorFlow TPU and TpuDriver C API entrypoints.
        unsafe {
            let compiler_lock = crate::TEST_GLOBAL_COMPILER_LOCK.lock();
            TfTpu_Initialize(false, 0, ptr::null());
            let cli_ptrs: [*const c_char; 2] = [c"--tpu_generation=v5e".as_ptr(), ptr::null()];
            TfTpu_Initialize(true, 2, cli_ptrs.as_ptr());
            TF_InitKernel();
            TFNPD_InitPlugin(ptr::null_mut(), ptr::null_mut());
            let mut tfnpd_params = TFNPD_PluginParams {
                struct_size: size_of::<TFNPD_PluginParams>(),
                priv_data: ptr::null_mut(),
                device_type: ptr::null(),
                compilation_device_name: ptr::null(),
                priority: 0,
                is_pluggable_device: false,
                use_pjrt_on_demand_compile: false,
                pad: 0,
            };
            assert_ne!(format!("{tfnpd_params:?}"), "");
            let tfnpd_api_ptr = TFNPD_InitPlugin(ptr::addr_of_mut!(tfnpd_params), ptr::null_mut());
            assert!(!tfnpd_api_ptr.is_null());
            assert_eq!((*tfnpd_api_ptr).struct_size, 176);
            assert_eq!(tfnpd_params.priority, 55);
            assert!(!tfnpd_params.is_pluggable_device);
            assert!(tfnpd_params.use_pjrt_on_demand_compile);
            assert_eq!(
                CStr::from_ptr(tfnpd_params.compilation_device_name).to_bytes(),
                b"XLA_TPU_JIT"
            );

            assert_eq!(
                SetGlobalTPUArrayOp_DoWork(0, ptr::null(), ptr::null_mut()),
                0
            );
            assert_eq!(
                SetGlobalTPUArrayOp_DoWork(4, ptr::null(), ptr::null_mut()),
                -1
            );
            let topo_proto = libtpu_core::proto::ProtoSchemaMessage::encode_proto(
                &libtpu_core::proto::TpuTopologyArgsProto {
                    version: Some(5),
                    chips_per_host_bounds: Some(libtpu_core::proto::TpuDimensionsProto {
                        x: 2,
                        y: 2,
                        z: 1,
                        w: 1,
                    }),
                    host_bounds: Some(libtpu_core::proto::TpuDimensionsProto {
                        x: 1,
                        y: 1,
                        z: 1,
                        w: 1,
                    }),
                    variant: Some(String::from("TPU v5 lite")),
                    chip_config_name: Some(String::from("1")),
                    ..libtpu_core::proto::TpuTopologyArgsProto::default()
                },
            );
            assert_eq!(
                SetGlobalTPUArrayOp_DoWork(
                    topo_proto.len(),
                    topo_proto.as_ptr().cast(),
                    ptr::null_mut()
                ),
                0
            );
            let bare_topo_proto = libtpu_core::proto::ProtoSchemaMessage::encode_proto(
                &libtpu_core::proto::TpuTopologyArgsProto {
                    version: Some(5),
                    ..libtpu_core::proto::TpuTopologyArgsProto::default()
                },
            );
            assert_eq!(
                SetGlobalTPUArrayOp_DoWork(
                    bare_topo_proto.len(),
                    bare_topo_proto.as_ptr().cast(),
                    ptr::null_mut()
                ),
                0
            );
            assert_eq!(
                SetGlobalTPUArrayOp_DoWork(1, c"\xff".as_ptr(), ptr::null_mut()),
                0
            );
            drop(compiler_lock);
            assert_eq!(
                InitializeCreateMeshGlobalState(0, ptr::null(), ptr::null_mut()),
                0
            );
            assert_eq!(
                ConfigureDistributedTpuOp_DoWork(
                    2,
                    ptr::null(),
                    ptr::null_mut(),
                    ptr::null_mut(),
                    ptr::null_mut(),
                ),
                -1
            );
            let cores_arr = [4_i32, 4_i32];
            let mut dist_cfg_len: usize = 0;
            let mut dist_cfg_ptr: *mut c_char = ptr::null_mut();
            assert_eq!(
                ConfigureDistributedTpuOp_DoWork(
                    0,
                    ptr::null(),
                    ptr::null_mut(),
                    ptr::null_mut(),
                    ptr::null_mut(),
                ),
                0
            );
            assert_eq!(
                ConfigureDistributedTpuOp_DoWork(
                    cores_arr.len(),
                    cores_arr.as_ptr(),
                    ptr::addr_of_mut!(dist_cfg_len),
                    ptr::addr_of_mut!(dist_cfg_ptr),
                    ptr::null_mut(),
                ),
                0
            );
            assert!(dist_cfg_len > 0);
            TpuConfigurationApi_FreeCharArray(dist_cfg_ptr);

            assert_eq!(TfTpu_GetTpuPartitionedCallParams(ptr::null_mut()), -1);
            let mut pcall_params = TpuPartitionedCall_Params {
                input_shape_opt: false,
                group_tensors_for_packing: false,
                pad0: 0,
                minimum_input_tensors_packing: 0,
                minimum_output_tensors_packing: 0,
                enable_auto_xla_input_sharding: false,
                pad1: [0; 3],
                auto_xla_input_sharding_dim: -1,
                scoped_allocator_for_tpu_anned_call: false,
                pad2: [0; 3],
            };
            assert_ne!(format!("{pcall_params:?}"), "");
            assert_eq!(
                TfTpu_GetTpuPartitionedCallParams(ptr::addr_of_mut!(pcall_params)),
                0
            );
            assert!(pcall_params.input_shape_opt);
            assert!(pcall_params.enable_variable_deduplication());

            TpuConfigurationApi_FreeCharArray(ptr::null_mut());
            TpuConfigurationApi_FreeCharArray(to_c_string("abc").into_raw());

            assert_eq!(
                TpuTransferManager_GetInfeedLayout(ptr::null(), ptr::null_mut()),
                -1
            );
            let shape_dims = [8_i64, 128];
            let host_shape = XLA_Shape {
                element_type: 11,
                rank: 2,
                dimensions: shape_dims.as_ptr(),
                minor_to_major: [0; 8],
                tile_dims: [0; 2],
            };
            let mut infeed_shape = host_shape;
            assert_ne!(format!("{host_shape:?}"), "");
            assert_eq!(
                TpuTransferManager_GetInfeedLayout(
                    ptr::addr_of!(host_shape),
                    ptr::addr_of_mut!(infeed_shape),
                ),
                0
            );
            assert_eq!(infeed_shape.tile_dims, [8, 128]);
            assert_eq!(infeed_shape.minor_to_major[0], 1);

            let (mut max_ids, mut max_uniques) = (0_i64, 0_i64);
            assert_eq!(
                SparseCore_GetMaxIdsAndUniques(
                    ptr::null(),
                    32,
                    16,
                    ptr::addr_of_mut!(max_ids),
                    ptr::addr_of_mut!(max_uniques),
                    ptr::null_mut(),
                ),
                -1
            );
            assert_eq!(
                SparseCore_GetMaxIdsAndUniques(
                    c"table_0".as_ptr(),
                    32,
                    16,
                    ptr::addr_of_mut!(max_ids),
                    ptr::addr_of_mut!(max_uniques),
                    ptr::null_mut(),
                ),
                128
            );
            assert!(max_ids >= 128 && max_uniques >= 64);

            let st1 = TpuStatus_New();
            assert_ne!(format!("{:?}", *st1), "");
            assert!(TpuStatus_Ok(st1));
            assert_eq!(TpuStatus_Code(st1), 0);
            assert!(!TpuStatus_Message(st1).is_null());
            TpuStatus_Set(ptr::null_mut(), 3, ptr::null(), 0);
            TpuStatus_Set(st1, 3, ptr::null(), 0);
            TpuStatus_Set(st1, 3, c"err".as_ptr(), 3);
            assert!(!TpuStatus_Ok(st1));
            TpuStatus_Free(st1);
            TpuStatus_Free(ptr::null_mut());

            let st2 = TpuStatus_Create(0, ptr::null());
            TpuStatus_Free(st2);
            let st3 = TpuStatus_Create(5, c"not found".as_ptr());
            TpuStatus_Free(st3);
            assert!(TpuStatus_Message(ptr::null()).is_null());
            assert_eq!(TpuStatus_Code(ptr::null()), -1);
            assert!(!TpuStatus_Ok(ptr::null()));

            TfTpuOrdinalSelector_Create(ptr::null_mut(), 2);
            let mut sel: *mut TfTpuOrdinalSelector = ptr::null_mut();
            TfTpuOrdinalSelector_Create(ptr::addr_of_mut!(sel), 2);
            assert_ne!(format!("{:?}", *sel), "");
            let mut ord: i64 = -1;
            let mut seed_val: u64 = 10;
            assert_eq!(
                TfTpuOrdinalSelector_GetOrdinal(
                    ptr::null(),
                    ptr::null_mut(),
                    ptr::addr_of_mut!(ord)
                ),
                -1
            );
            assert_eq!(
                TfTpuOrdinalSelector_GetOrdinal(sel, ptr::null_mut(), ptr::addr_of_mut!(ord)),
                0
            );
            assert_eq!(
                TfTpuOrdinalSelector_GetOrdinal(
                    sel,
                    ptr::addr_of_mut!(seed_val),
                    ptr::addr_of_mut!(ord)
                ),
                1
            );
            assert_eq!(seed_val, 11);
            TfTpuOrdinalSelector_DequeueFromCoreSelector(ptr::null_mut(), 0, 1);
            TfTpuOrdinalSelector_DequeueFromCoreSelector(sel, -1, 1);
            TfTpuOrdinalSelector_DequeueFromCoreSelector(sel, 0, -1);
            TfTpuOrdinalSelector_DequeueFromCoreSelector(sel, 0, 1);
            TfTpuOrdinalSelector_Destroy(sel);
            TfTpuOrdinalSelector_Destroy(ptr::null_mut());

            let topo = TpuUtil_GetTopologyPtr();
            assert!(!topo.is_null());
            assert_ne!(format!("{:?}", *topo), "");
            let spec = (*topo).hal.topology_spec();
            let tpu_gen = spec.generation;
            let expected_tc_per_chip =
                i32::try_from(tpu_gen.logical_devices_per_chip()).unwrap_or(1);
            let expected_sc_raw = i32::try_from(tpu_gen.sparse_cores_per_device()).unwrap_or(0);
            let expected_sc_per_chip = expected_tc_per_chip.saturating_mul(expected_sc_raw.max(1));
            let expected_chips = i32::try_from(spec.chips_per_host).unwrap_or(4);
            let expected_tc_total = expected_chips.saturating_mul(expected_tc_per_chip);
            let expected_sc_total = expected_chips.saturating_mul(expected_sc_per_chip);
            assert_eq!(
                TpuUtil_GetXlaPadSizeFromTpuTopology(),
                tpu_gen.xla_pad_size()
            );
            assert_eq!(
                TpuTopology_LogicalDevicesPerHost(topo, 0),
                expected_tc_total
            );
            assert_eq!(
                TpuTopology_LogicalDevicesPerHost(ptr::null(), 0),
                expected_tc_total
            );
            assert_eq!(
                TpuTopology_LogicalDevicesPerChip(topo, 0),
                expected_tc_per_chip
            );
            assert_eq!(
                TpuTopology_LogicalDevicesPerChip(topo, 1),
                expected_sc_per_chip
            );
            assert_eq!(TpuTopology_HostCount(topo), 1);
            assert_eq!(TpuTopology_ChipsPerHost(topo), expected_chips);
            assert_eq!(
                TpuTopology_ChipBounds_X(topo),
                i32::try_from(spec.chip_bounds.x).unwrap_or(1)
            );
            assert_eq!(
                TpuTopology_ChipBounds_Y(topo),
                i32::try_from(spec.chip_bounds.y).unwrap_or(1)
            );
            assert_eq!(
                TpuTopology_ChipBounds_Z(topo),
                i32::try_from(spec.chip_bounds.z).unwrap_or(1)
            );
            assert!(TpuTopology_HasChip(topo, 0, 0, 0));
            assert!(!TpuTopology_HasChip(topo, 9, 0, 0));
            assert!(!TpuTopology_HasChip(topo, -1, 0, 0));
            assert!(!TpuTopology_HasChip(topo, 0, -1, 0));
            assert!(!TpuTopology_HasChip(topo, 0, 0, -1));
            assert!(!TpuTopology_HasChip(topo, 0, 9, 0));
            assert!(!TpuTopology_HasChip(topo, 0, 0, 9));

            let c0 = TpuTopology_CoreForId(topo, 0, 0);
            assert!(!c0.is_null());
            assert_ne!(format!("{:?}", *c0), "");
            assert!(TpuTopology_CoreForId(topo, 0, 99).is_null());
            assert!(!TpuTopology_Core(topo, 0, 0, 0, 0, 0).is_null());
            assert!(TpuTopology_Core(topo, 0, 9, 9, 9, 0).is_null());
            assert_eq!(TpuTopology_NumCores(topo, 0), expected_tc_total);
            assert_eq!(TpuTopology_NumCores(topo, 1), expected_sc_total);
            TpuTopology_Cores(topo, 0, ptr::null_mut());
            let mut core_arr: Vec<*const TpuCoreLocation> =
                vec![ptr::null(); usize::try_from(expected_tc_total.max(1)).unwrap_or(1)];
            TpuTopology_Cores(topo, 0, core_arr.as_mut_ptr());
            assert!(core_arr.first().is_some_and(|p| !p.is_null()));
            assert_eq!(TpuTopology_IdForHost(topo, 0, 0, 0), 0);
            assert_eq!(TpuTopology_Version(topo), tpu_gen as i32);
            assert_eq!(
                TpuTopology_AvailableCoreCount(ptr::null(), 0),
                expected_tc_total
            );
            assert_eq!(TpuTopology_AvailableCoresPerChip(0), expected_tc_per_chip);
            assert_eq!(TpuTopology_AvailableCoresPerChip(1), expected_sc_per_chip);
            assert_eq!(
                TpuTopology_MaybeAvailableSparseCoresPerLogicalDevice(0),
                expected_sc_raw
            );

            let (mut x, mut y, mut z) = (-1, -1, -1);
            TpuCoreLocation_ChipCoordinates(
                ptr::null(),
                ptr::addr_of_mut!(x),
                ptr::addr_of_mut!(y),
                ptr::addr_of_mut!(z),
            );
            TpuCoreLocation_ChipCoordinates(
                c0,
                ptr::addr_of_mut!(x),
                ptr::addr_of_mut!(y),
                ptr::addr_of_mut!(z),
            );
            assert_eq!((x, y, z), (0, 0, 0));
            TpuCoreLocation_HostCoordinates(
                ptr::null(),
                ptr::addr_of_mut!(x),
                ptr::addr_of_mut!(y),
                ptr::addr_of_mut!(z),
            );
            TpuCoreLocation_HostCoordinates(
                c0,
                ptr::addr_of_mut!(x),
                ptr::addr_of_mut!(y),
                ptr::addr_of_mut!(z),
            );
            assert_eq!(TpuCoreLocation_Index(ptr::null()), -1);
            assert_eq!(TpuCoreLocation_Index(c0), 0);
            assert_eq!(TpuCoreLocation_Id(ptr::null()), -1);
            assert_eq!(TpuCoreLocation_Id(c0), 0);
            let host_loc = TpuHostLocation {
                host_id: 2,
                host_coords: [0, 0, 0],
                num_cores: 4,
            };
            assert_ne!(format!("{host_loc:?}"), "");
            assert_eq!(TpuHostLocation_Id(ptr::null()), 0);
            assert_eq!(TpuHostLocation_Id(ptr::addr_of!(host_loc)), 2);
            assert_eq!(TpuHostLocation_NumCores(ptr::null(), 0), 4);
            assert_eq!(TpuHostLocation_NumCores(ptr::addr_of!(host_loc), 0), 4);
            let host_loc_zero = TpuHostLocation {
                host_id: 0,
                host_coords: [0, 0, 0],
                num_cores: 0,
            };
            assert_eq!(TpuHostLocation_NumCores(ptr::addr_of!(host_loc_zero), 0), 4);
            TpuHostLocation_Cores(ptr::null(), 0, core_arr.as_mut_ptr());

            let ms = TpuMeshState_Create();
            assert_ne!(format!("{:?}", *ms), "");
            assert!(!TpuMeshState_MeshCommonState(ms).is_null());
            assert!(TpuMeshState_MeshCommonState(ptr::null()).is_null());
            TpuMeshState_Free(ms);
            TpuMeshState_Free(ptr::null_mut());

            let st_prof = TpuStatus_New();
            TpuProfiler_Create(ptr::null_mut(), st_prof);
            let mut prof: *mut TpuProfiler = ptr::null_mut();
            TpuProfiler_Create(ptr::addr_of_mut!(prof), st_prof);
            assert_ne!(format!("{:?}", *prof), "");
            TpuProfiler_Start(ptr::null_mut(), st_prof);
            TpuProfiler_Stop(ptr::null_mut(), st_prof);
            TpuProfiler_Stop(prof, st_prof);
            TpuProfiler_Start(prof, st_prof);
            TpuProfiler_Start(prof, st_prof);
            TpuProfiler_Stop(prof, st_prof);
            let mut direct_buf = [0_u8; 64];
            let mut direct_cap: usize = direct_buf.len();
            TpuProfiler_CollectData(
                prof,
                st_prof,
                direct_buf.as_mut_ptr(),
                ptr::addr_of_mut!(direct_cap),
            );
            let mut sz: usize = 0;
            TpuProfiler_CollectData(
                ptr::null_mut(),
                st_prof,
                ptr::null_mut(),
                ptr::addr_of_mut!(sz),
            );
            TpuProfiler_CollectData(prof, st_prof, ptr::null_mut(), ptr::addr_of_mut!(sz));
            assert!(sz > 0);
            let mut prof_buf = vec![0_u8; sz];
            TpuProfiler_CollectData(prof, st_prof, prof_buf.as_mut_ptr(), ptr::addr_of_mut!(sz));
            TpuProfiler_Destroy(prof);
            TpuProfiler_Destroy(ptr::null_mut());
            TpuStatus_Free(st_prof);

            let emb = TpuEmbeddingEngineState_Create();
            assert_ne!(format!("{:?}", *emb), "");
            assert!(!TpuEmbeddingEngineState_GetState(emb).is_null());
            let mut emb_out_sz: usize = 0;
            let mut emb_out_ptr: *mut c_char = ptr::null_mut();
            let mut emb_params = TpuEmbeddingEngine_ExecutePartitioner_Params {
                struct_size: size_of::<TpuEmbeddingEngine_ExecutePartitioner_Params>(),
                priv_data: ptr::null_mut(),
                tpu_embedding_config_bytes: ptr::null(),
                tpu_embedding_config_size: 0,
                common_config_string_size: ptr::addr_of_mut!(emb_out_sz),
                common_config_string: ptr::addr_of_mut!(emb_out_ptr),
                status: ptr::null_mut(),
            };
            assert_ne!(format!("{emb_params:?}"), "");
            assert_eq!(TpuEmbeddingEngine_ExecutePartitioner(ptr::null_mut()), 0);
            assert_eq!(
                TpuEmbeddingEngine_ExecutePartitioner(ptr::addr_of_mut!(emb_params)),
                0
            );
            assert!(emb_out_sz > 0 && !emb_out_ptr.is_null());
            TpuConfigurationApi_FreeCharArray(emb_out_ptr);
            emb_params.tpu_embedding_config_bytes = c"tbl".as_ptr();
            emb_params.tpu_embedding_config_size = 3;
            emb_params.common_config_string_size = ptr::null_mut();
            emb_params.common_config_string = ptr::null_mut();
            assert_eq!(
                TpuEmbeddingEngine_ExecutePartitioner(ptr::addr_of_mut!(emb_params)),
                0
            );
            emb_params.struct_size = 0;
            assert_eq!(
                TpuEmbeddingEngine_ExecutePartitioner(ptr::addr_of_mut!(emb_params)),
                -1
            );

            let mut mem_sz: usize = 0;
            let mut mem_ptr: *mut c_char = ptr::null_mut();
            let mut cfg_mem = TpuEmbeddingEngine_ConfigureMemory_Params {
                struct_size: size_of::<TpuEmbeddingEngine_ConfigureMemory_Params>(),
                priv_data: ptr::null_mut(),
                num_inputs: 1,
                pad: 0,
                common_config_string: ptr::null(),
                common_config_string_size: 0,
                task_host_config_size: ptr::addr_of_mut!(mem_sz),
                task_host_config: ptr::addr_of_mut!(mem_ptr),
                status: ptr::null_mut(),
            };
            assert_eq!(TpuEmbeddingEngine_ConfigureMemory(ptr::null_mut()), 0);
            assert_eq!(
                TpuEmbeddingEngine_ConfigureMemory(ptr::addr_of_mut!(cfg_mem)),
                0
            );
            TpuConfigurationApi_FreeCharArray(mem_ptr);
            cfg_mem.common_config_string = c"custom_mem".as_ptr();
            cfg_mem.common_config_string_size = 10;
            cfg_mem.task_host_config_size = ptr::null_mut();
            cfg_mem.task_host_config = ptr::null_mut();
            assert_eq!(
                TpuEmbeddingEngine_ConfigureMemory(ptr::addr_of_mut!(cfg_mem)),
                0
            );
            cfg_mem.struct_size = 0;
            assert_eq!(
                TpuEmbeddingEngine_ConfigureMemory(ptr::addr_of_mut!(cfg_mem)),
                -1
            );

            let mut col_sz: usize = 0;
            let mut col_mem = TpuEmbeddingEngine_CollateMemory_Params {
                struct_size: size_of::<TpuEmbeddingEngine_CollateMemory_Params>(),
                priv_data: ptr::null_mut(),
                memory_configs_size: 0,
                memory_configs: ptr::null(),
                collated_size: ptr::addr_of_mut!(col_sz),
                merged_memory_config: ptr::null_mut(),
                status: ptr::null_mut(),
            };
            assert_eq!(TpuEmbeddingEngine_CollateMemory(ptr::null_mut()), 0);
            assert_eq!(
                TpuEmbeddingEngine_CollateMemory(ptr::addr_of_mut!(col_mem)),
                0
            );
            col_mem.collated_size = ptr::null_mut();
            assert_eq!(
                TpuEmbeddingEngine_CollateMemory(ptr::addr_of_mut!(col_mem)),
                0
            );
            col_mem.struct_size = 0;
            assert_eq!(
                TpuEmbeddingEngine_CollateMemory(ptr::addr_of_mut!(col_mem)),
                -1
            );

            let mut net_sz: usize = 0;
            let mut net_ptr: *mut c_char = ptr::null_mut();
            let mut cfg_host = TpuEmbeddingEngine_ConfigureHost_Params {
                struct_size: size_of::<TpuEmbeddingEngine_ConfigureHost_Params>(),
                priv_data: ptr::null_mut(),
                num_inputs: 1,
                pad: 0,
                common_config_string: ptr::null(),
                common_config_string_size: 0,
                task_host_config: ptr::null(),
                task_host_config_size: 0,
                tpu_embedding_config_bytes: ptr::null(),
                tpu_embedding_config_size: 0,
                network_config_size: ptr::addr_of_mut!(net_sz),
                network_config: ptr::addr_of_mut!(net_ptr),
                status: ptr::null_mut(),
            };
            assert_eq!(TpuEmbeddingEngine_ConfigureHost(ptr::null_mut()), 0);
            assert_eq!(
                TpuEmbeddingEngine_ConfigureHost(ptr::addr_of_mut!(cfg_host)),
                0
            );
            TpuConfigurationApi_FreeCharArray(net_ptr);
            cfg_host.common_config_string = c"host_1".as_ptr();
            cfg_host.common_config_string_size = 6;
            cfg_host.network_config_size = ptr::null_mut();
            cfg_host.network_config = ptr::null_mut();
            assert_eq!(
                TpuEmbeddingEngine_ConfigureHost(ptr::addr_of_mut!(cfg_host)),
                0
            );
            cfg_host.struct_size = 0;
            assert_eq!(
                TpuEmbeddingEngine_ConfigureHost(ptr::addr_of_mut!(cfg_host)),
                -1
            );

            let mut conn_hosts = TpuEmbeddingEngine_ConnectHosts_Params {
                struct_size: size_of::<TpuEmbeddingEngine_ConnectHosts_Params>(),
                priv_data: ptr::null_mut(),
                network_configs: ptr::null(),
                network_configs_size: 0,
                status: ptr::null_mut(),
            };
            assert_eq!(TpuEmbeddingEngine_ConnectHosts(ptr::null_mut()), 0);
            assert_eq!(
                TpuEmbeddingEngine_ConnectHosts(ptr::addr_of_mut!(conn_hosts)),
                0
            );
            conn_hosts.struct_size = 0;
            assert_eq!(
                TpuEmbeddingEngine_ConnectHosts(ptr::addr_of_mut!(conn_hosts)),
                -1
            );

            let mut fin_params = TpuEmbeddingEngine_Finalize_Params {
                struct_size: size_of::<TpuEmbeddingEngine_Finalize_Params>(),
                priv_data: ptr::null_mut(),
                common_config_string: ptr::null(),
                common_config_string_size: 0,
                task_host_config: ptr::null(),
                task_host_config_size: 0,
                mesh_common_state: ptr::null(),
                status: ptr::null_mut(),
            };
            assert_eq!(TpuEmbeddingEngine_Finalize(ptr::null_mut()), -1);
            assert!(!TpuEmbeddingEngine_IsInitialized(ptr::null()));
            assert_eq!(
                TpuEmbeddingEngine_Finalize(ptr::addr_of_mut!(fin_params)),
                0
            );
            let mut is_init_bool = false;
            let init_params = TpuEmbeddingEngine_IsInitialized_Params {
                struct_size: size_of::<TpuEmbeddingEngine_IsInitialized_Params>(),
                priv_data: ptr::null_mut(),
                config_string: ptr::null(),
                config_string_size: 0,
                is_embedding_initialized: ptr::addr_of_mut!(is_init_bool),
                status: ptr::null_mut(),
            };
            assert!(TpuEmbeddingEngine_IsInitialized(ptr::addr_of!(init_params)));
            assert!(is_init_bool);
            let init_params_null_out = TpuEmbeddingEngine_IsInitialized_Params {
                struct_size: 0,
                priv_data: ptr::null_mut(),
                config_string: ptr::null(),
                config_string_size: 0,
                is_embedding_initialized: ptr::null_mut(),
                status: ptr::null_mut(),
            };
            assert!(TpuEmbeddingEngine_IsInitialized(ptr::addr_of!(
                init_params_null_out
            )));

            let mut wr_buf = [7_u8; 16];
            let mut rd_buf = [0_u8; 16];
            let mut rd_floats = [0.0_f32; 4];
            let mut num_rw: usize = 0;
            let mut wr_params = TpuEmbeddingEngine_WriteParameters_Params {
                struct_size: size_of::<TpuEmbeddingEngine_WriteParameters_Params>(),
                priv_data: ptr::null_mut(),
                table_name: ptr::null(),
                table_name_len: 0,
                parameters: ptr::null(),
                parameters_out: ptr::null_mut(),
                num_parameters: 4,
                num_parameters_written_or_read: ptr::addr_of_mut!(num_rw),
                status: ptr::null_mut(),
            };
            assert_eq!(TpuEmbeddingEngine_WriteParameters(ptr::null_mut()), 0);
            assert_eq!(
                TpuEmbeddingEngine_WriteParameters(ptr::addr_of_mut!(wr_params)),
                0
            );
            assert_eq!(num_rw, 4);
            wr_params.parameters = wr_buf.as_mut_ptr().cast();
            wr_params.num_parameters_written_or_read = ptr::null_mut();
            assert_eq!(
                TpuEmbeddingEngine_WriteParameters(ptr::addr_of_mut!(wr_params)),
                0
            );
            wr_params.struct_size = 0;
            assert_eq!(
                TpuEmbeddingEngine_WriteParameters(ptr::addr_of_mut!(wr_params)),
                -1
            );
            wr_params.struct_size = size_of::<TpuEmbeddingEngine_WriteParameters_Params>();
            wr_params.parameters = ptr::null();
            assert_eq!(TpuEmbeddingEngine_ReadParameters(ptr::null_mut()), 0);
            assert_eq!(
                TpuEmbeddingEngine_ReadParameters(ptr::addr_of_mut!(wr_params)),
                0
            );
            wr_params.parameters = rd_buf.as_mut_ptr().cast();
            assert_eq!(
                TpuEmbeddingEngine_ReadParameters(ptr::addr_of_mut!(wr_params)),
                0
            );
            assert_eq!(rd_buf, [7_u8; 16]);
            wr_params.priv_data = c"custom_table".as_ptr().cast_mut().cast();
            wr_params.parameters = wr_buf.as_mut_ptr().cast();
            assert_eq!(
                TpuEmbeddingEngine_WriteParameters(ptr::addr_of_mut!(wr_params)),
                0
            );
            rd_buf = [0_u8; 16];
            wr_params.parameters = rd_buf.as_mut_ptr().cast();
            assert_eq!(
                TpuEmbeddingEngine_ReadParameters(ptr::addr_of_mut!(wr_params)),
                0
            );
            assert_eq!(rd_buf, [7_u8; 16]);
            wr_params.priv_data = ptr::null_mut();
            wr_params.table_name = c"named_table".as_ptr();
            wr_params.table_name_len = 11;
            wr_params.parameters = wr_buf.as_mut_ptr().cast();
            wr_params.num_parameters_written_or_read = ptr::addr_of_mut!(num_rw);
            assert_eq!(
                TpuEmbeddingEngine_WriteParameters(ptr::addr_of_mut!(wr_params)),
                0
            );
            wr_params.parameters = ptr::null();
            wr_params.parameters_out = rd_floats.as_mut_ptr();
            assert_eq!(
                TpuEmbeddingEngine_ReadParameters(ptr::addr_of_mut!(wr_params)),
                0
            );
            assert_eq!(num_rw, 4);
            wr_params.struct_size = 0;
            assert_eq!(
                TpuEmbeddingEngine_ReadParameters(ptr::addr_of_mut!(wr_params)),
                -1
            );

            let fixed = TpuEmbeddingTensorBatchFixedState_Create();
            TpuEmbeddingTensorBatchFixedState_Destroy(fixed);
            TpuEmbeddingTensorBatchFixedState_Destroy(ptr::null_mut());

            let dummy_indices = [0_i32; 4];
            let dummy_weights = [1.0_f32; 4];
            let mut enq_params = TpuEmbeddingEngine_EnqueueTensorBatch_Params {
                struct_size: size_of::<TpuEmbeddingEngine_EnqueueTensorBatch_Params>(),
                priv_data: ptr::null_mut(),
                sample_indices: ptr::null(),
                embedding_indices: ptr::null(),
                aggregation_weights: ptr::null(),
                num_samples: 0,
                status: ptr::null_mut(),
            };
            assert_eq!(TpuEmbeddingEngine_EnqueueTensorBatch(ptr::null_mut()), 0);
            assert_eq!(
                TpuEmbeddingEngine_EnqueueTensorBatch(ptr::addr_of_mut!(enq_params)),
                0
            );
            enq_params.sample_indices = dummy_indices.as_ptr().cast();
            enq_params.embedding_indices = dummy_indices.as_ptr().cast();
            enq_params.aggregation_weights = dummy_weights.as_ptr().cast();
            assert_eq!(
                TpuEmbeddingEngine_EnqueueTensorBatch(ptr::addr_of_mut!(enq_params)),
                0
            );
            enq_params.num_samples = 8;
            assert_eq!(
                TpuEmbeddingEngine_EnqueueTensorBatch(ptr::addr_of_mut!(enq_params)),
                0
            );
            enq_params.struct_size = 0;
            assert_eq!(
                TpuEmbeddingEngine_EnqueueTensorBatch(ptr::addr_of_mut!(enq_params)),
                -1
            );

            let mut xla_out = TpuSerializedProto {
                bytes: ptr::null_mut(),
                size: 0,
            };
            let mut comp_params = TpuEmbeddingEngine_Computation_Params {
                struct_size: size_of::<TpuEmbeddingEngine_Computation_Params>(),
                priv_data: ptr::null_mut(),
                tpu_embedding_config_bytes: ptr::null(),
                tpu_embedding_config_size: 0,
                deduplication_tuple_mask_bytes: ptr::null(),
                deduplication_tuple_mask_size: 0,
                hbm_buffers_config_bytes: ptr::null(),
                hbm_buffers_config_size: 0,
                tpu_topology_bytes: ptr::null(),
                tpu_topology_size: 0,
                xla_computation_out: ptr::addr_of_mut!(xla_out),
                status: ptr::null_mut(),
            };
            assert_eq!(
                TpuEmbeddingEngine_RecvActivationsComputation(ptr::null_mut()),
                0
            );
            assert_eq!(
                TpuEmbeddingEngine_RecvActivationsComputation(ptr::addr_of_mut!(comp_params)),
                0
            );
            assert!(!xla_out.bytes.is_null() && xla_out.size > 0);
            TpuConfigurationApi_FreeCharArray(xla_out.bytes);
            comp_params.xla_computation_out = ptr::null_mut();
            assert_eq!(
                TpuEmbeddingEngine_RecvTPUEmbeddingDeduplicationDataComputation(ptr::addr_of_mut!(
                    comp_params
                )),
                0
            );
            assert_eq!(
                TpuEmbeddingEngine_SendTPUEmbeddingGradientsComputation(ptr::addr_of_mut!(
                    comp_params
                )),
                0
            );
            assert_eq!(
                TpuEmbeddingEngine_DedupDataSizeComputation(ptr::addr_of_mut!(comp_params)),
                0
            );
            assert_eq!(
                TpuEmbeddingEngine_DedupDataTupleMaskComputation(ptr::addr_of_mut!(comp_params)),
                0
            );
            comp_params.struct_size = 0;
            assert_eq!(
                TpuEmbeddingEngine_DedupDataTupleMaskComputation(ptr::addr_of_mut!(comp_params)),
                -1
            );
            TpuEmbeddingEngineState_Free(emb);
            TpuEmbeddingEngineState_Free(ptr::null_mut());

            TpuDriver_Initialize(ptr::null_mut(), false);
            let mut drv_fn_init: TpuDriverFn = std::mem::zeroed();
            TpuDriver_Initialize(ptr::addr_of_mut!(drv_fn_init), true);
            assert!(!drv_fn_init.open.is_null());

            let drv = TpuDriver_Open(c"local://".as_ptr());
            assert!(!(*drv).fn_table.is_null());
            assert_ne!(format!("{:?}{:?}", *drv, *(*drv).fn_table), "");
            assert_eq!(
                TpuDriver_ComputeLinearizedBytesFromShape(ptr::null_mut(), 16),
                0
            );
            assert_eq!(TpuDriver_ComputeLinearizedBytesFromShape(drv, 16), 256);
            assert!(
                TpuDriver_CompileProgramFromText(ptr::null_mut(), ptr::null(), 1, 0, ptr::null())
                    .is_null()
            );
            let cp_text = TpuDriver_CompileProgramFromText(
                drv,
                c"HloModule text_add".as_ptr(),
                1,
                0,
                ptr::null(),
            );
            assert!(!cp_text.is_null());
            assert!(TpuDriver_GetCompiledProgramShape(ptr::null_mut(), cp_text).is_null());
            assert!(TpuDriver_GetCompiledProgramShape(drv, ptr::null()).is_null());
            let cp_shape = TpuDriver_GetCompiledProgramShape(drv, cp_text);
            assert!(!cp_shape.is_null());
            assert_ne!(
                cp_shape.cast::<std::ffi::c_void>(),
                cp_text.cast::<std::ffi::c_void>()
            );
            TpuDriver_FreeCompiledProgramShape(cp_shape);
            TpuDriver_FreeCompiledProgramShape(ptr::null_mut());
            TpuDriver_FreeCompiledProgramHandle(cp_text);
            let cp_text_null =
                TpuDriver_CompileProgramFromText(drv, ptr::null(), 1, 0, ptr::null());
            TpuDriver_FreeCompiledProgramHandle(cp_text_null);
            TpuDriver_AddCallback(drv, ptr::null_mut(), None, ptr::null_mut());
            assert_eq!(
                std::ffi::CStr::from_ptr(TpuDriver_Version()).to_bytes(),
                b"0.0.54"
            );

            let st_reset_ok = TpuDriver_Reset(drv);
            assert!(TpuStatus_Ok(st_reset_ok));
            TpuStatus_Free(st_reset_ok);
            let st_reset_err = TpuDriver_Reset(ptr::null_mut());
            assert!(!TpuStatus_Ok(st_reset_err));
            TpuStatus_Free(st_reset_err);

            assert!(TpuDriver_QuerySystemInfo(ptr::null_mut()).is_null());
            TpuDriver_FreeSystemInfo(ptr::null_mut());
            let sys_info = TpuDriver_QuerySystemInfo(drv);
            assert!(!sys_info.is_null());
            assert_ne!(format!("{:?}", *sys_info), "");
            TpuDriver_FreeSystemInfo(sys_info);

            assert!(TpuDriver_Compile(ptr::null_mut(), ptr::null(), 1, 0, ptr::null()).is_null());
            TpuDriver_FreeCompiledProgramHandle(ptr::null_mut());
            let hlo_src_bytes = b"module @add { stablehlo.add }";
            let hlo_proto = crate::tpu_driver_types::HloProto {
                buffer: hlo_src_bytes.as_ptr().cast(),
                size: i64::try_from(hlo_src_bytes.len()).unwrap_or(0),
            };
            assert_ne!(format!("{hlo_proto:?}"), "");
            let cp_default = TpuDriver_Compile(drv, ptr::null(), 1, 0, ptr::null());
            assert!(!cp_default.is_null());
            assert_ne!(format!("{:?}", *cp_default), "");
            TpuDriver_FreeCompiledProgramHandle(cp_default);
            let bad_hlo = crate::tpu_driver_types::HloProto {
                buffer: b"".as_ptr().cast(),
                size: 0,
            };
            let cp_bad = TpuDriver_Compile(drv, ptr::addr_of!(bad_hlo), 1, 0, ptr::null());
            TpuDriver_FreeCompiledProgramHandle(cp_bad);
            let cp_handle = TpuDriver_Compile(drv, ptr::addr_of!(hlo_proto), 1, 0, ptr::null());
            assert!(!cp_handle.is_null());

            assert!(TpuDriver_LoadProgram(ptr::null_mut(), 0, cp_handle, 0, ptr::null()).is_null());
            let lp_default = TpuDriver_LoadProgram(drv, 0, ptr::null(), 0, ptr::null());
            let unl_ev0 = TpuDriver_UnloadProgram(drv, lp_default, 0, ptr::null());
            TpuDriver_FreeEvent(unl_ev0);
            let lp_handle = TpuDriver_LoadProgram(drv, 0, cp_handle, 0, ptr::null());
            assert!(!lp_handle.is_null());
            assert_ne!(format!("{:?}", *lp_handle), "");

            assert!(TpuDriver_Allocate(ptr::null_mut(), 0, 0, 16, 0, ptr::null()).is_null());
            let drv_b0 = TpuDriver_Allocate(drv, 0, 0, 16, 0, ptr::null());
            let drv_b1 = TpuDriver_AllocateShape(drv, 0, 0, 16, 0, ptr::null());
            let drv_b_out = TpuDriver_AllocateTuple(drv, 0, 0, 2, ptr::null(), 0, ptr::null());
            assert!(!drv_b0.is_null() && !drv_b1.is_null() && !drv_b_out.is_null());
            assert_ne!(format!("{:?}", *drv_b0), "");

            let h2d_src = [1_u8; 16];
            let mut d2h_dst = [0_u8; 16];
            TpuDriver_FreeEvent(TpuDriver_TransferToDevice(
                ptr::null_mut(),
                ptr::null(),
                ptr::null_mut(),
                0,
                ptr::null(),
            ));
            let ev_h2d =
                TpuDriver_TransferToDevice(drv, h2d_src.as_ptr().cast(), drv_b0, 0, ptr::null());
            TpuDriver_FreeEvent(ev_h2d);

            TpuDriver_FreeEvent(TpuDriver_TransferFromDeviceToDevice(
                ptr::null_mut(),
                ptr::null_mut(),
                ptr::null_mut(),
                0,
                ptr::null(),
            ));
            let ev_d2d = TpuDriver_TransferFromDeviceToDevice(drv, drv_b0, drv_b1, 0, ptr::null());
            TpuDriver_FreeEvent(ev_d2d);

            TpuDriver_FreeEvent(TpuDriver_TransferFromDevice(
                ptr::null_mut(),
                ptr::null_mut(),
                ptr::null_mut(),
                0,
                ptr::null(),
            ));
            let ev_d2h = TpuDriver_TransferFromDevice(
                drv,
                drv_b1,
                d2h_dst.as_mut_ptr().cast(),
                0,
                ptr::null(),
            );
            assert_eq!(d2h_dst, h2d_src);

            let da = crate::tpu_driver_types::DeviceAssignment {
                replica_count: 1,
                computation_count: 1,
            };
            assert_ne!(format!("{da:?}"), "");
            let in_bufs = [drv_b0, drv_b1];
            let out_bufs = [drv_b_out];
            TpuDriver_FreeEvent(TpuDriver_ExecuteProgram(
                ptr::null_mut(),
                ptr::null_mut(),
                0,
                ptr::null(),
                0,
                ptr::null(),
                da,
                0,
                ptr::null(),
            ));
            let ev_exec = TpuDriver_ExecuteProgram(
                drv,
                lp_handle,
                2,
                in_bufs.as_ptr(),
                1,
                out_bufs.as_ptr(),
                da,
                0,
                ptr::null(),
            );
            assert_ne!(format!("{:?}", *ev_exec), "");

            let wait_events = [ev_d2h, ev_exec];
            let st_wait_ok = TpuDriver_WaitForEvents(drv, 2, wait_events.as_ptr(), 1000);
            assert!(TpuStatus_Ok(st_wait_ok));
            TpuStatus_Free(st_wait_ok);
            let st_wait_err = TpuDriver_WaitForEvents(ptr::null_mut(), 0, ptr::null(), 0);
            assert!(!TpuStatus_Ok(st_wait_err));
            TpuStatus_Free(st_wait_err);
            TpuDriver_FreeEvent(ev_d2h);
            TpuDriver_FreeEvent(ev_exec);
            TpuDriver_FreeEvent(ptr::null_mut());

            let mut lin_dst = [0_u8; 16];
            let st_lin_err =
                TpuDriver_LinearizeShape(ptr::null_mut(), ptr::null_mut(), ptr::null(), 16);
            assert!(!TpuStatus_Ok(st_lin_err));
            TpuStatus_Free(st_lin_err);
            let st_lin_ok = TpuDriver_LinearizeShape(
                drv,
                lin_dst.as_mut_ptr().cast(),
                h2d_src.as_ptr().cast(),
                16,
            );
            assert!(TpuStatus_Ok(st_lin_ok));
            TpuStatus_Free(st_lin_ok);
            let st_delin_err =
                TpuDriver_DelinearizeShape(ptr::null_mut(), ptr::null_mut(), ptr::null(), 16);
            assert!(!TpuStatus_Ok(st_delin_err));
            TpuStatus_Free(st_delin_err);
            let st_delin_ok = TpuDriver_DelinearizeShape(
                drv,
                d2h_dst.as_mut_ptr().cast(),
                lin_dst.as_ptr().cast(),
                16,
            );
            assert!(TpuStatus_Ok(st_delin_ok));
            TpuStatus_Free(st_delin_ok);

            TpuDriver_FreeEvent(TpuDriver_Deallocate(
                ptr::null_mut(),
                ptr::null_mut(),
                0,
                ptr::null(),
            ));
            for b_ptr in [drv_b0, drv_b1, drv_b_out] {
                let ev_dealloc = TpuDriver_Deallocate(drv, b_ptr, 0, ptr::null());
                TpuDriver_FreeEvent(ev_dealloc);
            }
            TpuDriver_FreeEvent(TpuDriver_UnloadProgram(
                ptr::null_mut(),
                ptr::null_mut(),
                0,
                ptr::null(),
            ));
            let ev_unload = TpuDriver_UnloadProgram(drv, lp_handle, 0, ptr::null());
            TpuDriver_FreeEvent(ev_unload);
            TpuDriver_FreeCompiledProgramHandle(cp_handle);

            // Exercise all 21 C ABI alias entrypoints
            let st_alias = TpuStatus_New();
            TpuStatus_Destroy(st_alias);
            let st_drv_alias = TpuStatus_New();
            TpuDriver_FreeStatus(st_drv_alias);
            let cp_prog_alias =
                TpuDriver_CompileProgram(drv, ptr::addr_of!(hlo_proto), 1, 0, ptr::null());
            assert!(!cp_prog_alias.is_null());
            let cp_prog_shape = TpuDriver_GetCompiledProgramShape(drv, cp_prog_alias);
            assert!(!cp_prog_shape.is_null());
            TpuDriver_FreeCompiledProgramShape(cp_prog_shape);
            TpuDriver_FreeCompiledProgramHandle(cp_prog_alias);
            let st_wait_ev_alias = TpuDriver_WaitForEvent(drv, 0, ptr::null(), 100);
            assert!(TpuStatus_Ok(st_wait_ev_alias));
            TpuDriver_FreeStatus(st_wait_ev_alias);

            let topo_ptr = TpuUtil_GetTopologyPtr();
            let avail_core0 = TpuTopology_AnAvailableCore(topo_ptr, 0);
            assert!(!avail_core0.is_null());
            let mut avail_cores: [*const TpuCoreLocation; 16] = [ptr::null(); 16];
            TpuTopology_AvailableCores(topo_ptr, 0, avail_cores.as_mut_ptr());
            assert_eq!(avail_cores[0], avail_core0);
            let avail_cnt = TpuTopology_AvailableCoresCount(topo_ptr, 0);
            assert!(avail_cnt > 0);
            let mut cx = 0;
            let mut cy = 0;
            let mut cz = 0;
            TpuTopology_ChipCoordinates(
                avail_core0,
                ptr::addr_of_mut!(cx),
                ptr::addr_of_mut!(cy),
                ptr::addr_of_mut!(cz),
            );
            assert!(TpuTopology_ChipCount(topo_ptr) > 0);
            assert_eq!(TpuTopology_CoreCount(topo_ptr, 0), avail_cnt);
            assert_eq!(TpuTopology_CoreId(avail_core0), 0);
            assert_eq!(TpuTopology_CoreIndexOnChip(avail_core0), 0);
            TpuTopology_CoreLocations(topo_ptr, 0, avail_cores.as_mut_ptr());
            assert_eq!(TpuTopology_CurrentHost(topo_ptr), 0);
            assert!(TpuTopology_HostBounds_X(topo_ptr) >= 1);
            assert!(TpuTopology_HostBounds_Y(topo_ptr) >= 1);
            assert!(TpuTopology_HostBounds_Z(topo_ptr) >= 1);
            TpuTopology_HostLocations(ptr::null(), 0, avail_cores.as_mut_ptr());

            let st_dist = TpuStatus_New();
            assert_eq!(WaitForDistributedTpuOp_DoWork(0, 1, st_dist), -1);
            assert_eq!(WaitForDistributedTpuOp_DoWork(1, 0, st_dist), -1);
            assert_eq!(WaitForDistributedTpuOp_DoWork(1, 4, st_dist), 0);
            assert_eq!(InitializeHostForDistributedTpuOp_DoWork(-1, st_dist), -1);
            assert_eq!(InitializeHostForDistributedTpuOp_DoWork(0, st_dist), 0);
            assert_eq!(SetGlobalTPUArrayOp(0, ptr::null(), st_dist), 0);
            assert_eq!(DisconnectDistributedTpuChipsOp_DoWork(st_dist), 0);
            assert_eq!(ShutdownDistributedTpuOp_DoWork(st_dist), 0);
            assert_eq!(TpuNodeContext_Initialize(-1, st_dist), -1);
            assert_eq!(TpuNodeContext_Initialize(0, st_dist), 0);
            assert!(TpuNodeContext_Create(-1, st_dist).is_null());
            let node_ctx = TpuNodeContext_Create(0, st_dist);
            assert!(!node_ctx.is_null());
            TpuMeshState_Free(node_ctx);
            assert_eq!(TpuNodeContext_CloseTpuHost(st_dist), 0);
            assert_eq!(TpuNodeContext_StopChipHeartbeats(st_dist), 0);
            assert!(!TpuNodeContext_CompilationsDisabled());
            assert_eq!(TpuCompile_CompileAndBuild(ptr::null(), 0, st_dist), -1);
            assert_eq!(TpuCompile_CompileAndBuild(ptr::null(), 4, st_dist), -1);
            assert_eq!(TpuCompile_CompileAndBuild(c"mlir".as_ptr(), 4, st_dist), 0);
            assert_eq!(
                TpuCompile_XrtCompileAndBuild(c"mlir".as_ptr(), 4, st_dist),
                0
            );
            assert_eq!(TpuExecutable_LoadProgramAndEnqueueToStream(-1, st_dist), -1);
            assert_eq!(TpuExecutable_LoadProgramAndEnqueueToStream(0, st_dist), 0);
            let res_mgr = TpuResourceMgr_Create();
            assert!(!res_mgr.is_null());
            TpuResourceMgr_Destroy(res_mgr);

            // Cover remaining branches in driver, runtime, topology, and embedding C APIs
            assert!(TpuDriver_Open(c"".as_ptr()).is_null());
            let drv_null = TpuDriver_Open(ptr::null());
            assert!(!drv_null.is_null());
            TpuDriver_Close(drv_null);
            let drv_v6e = TpuDriver_Open(c"local://v6e".as_ptr());
            assert!(!drv_v6e.is_null());
            TpuDriver_Close(drv_v6e);

            assert!(!TpuTopology_CoreForId(topo_ptr, 1, 0).is_null());
            assert!(TpuTopology_CoreForId(topo_ptr, 99, 0).is_null());

            let neg_cores = [-1_i32];
            let mut bad_cfg_out: *mut c_char = ptr::null_mut();
            let mut bad_cfg_len: usize = 0;
            assert_eq!(
                ConfigureDistributedTpuOp_DoWork(
                    1,
                    neg_cores.as_ptr(),
                    ptr::addr_of_mut!(bad_cfg_len),
                    ptr::addr_of_mut!(bad_cfg_out),
                    st_dist,
                ),
                -1
            );
            TpuStatus_Set(st_dist, 3, c"null-term-err".as_ptr(), -1);
            assert!(!TpuStatus_Ok(st_dist));

            let mut max_ids_out = 0_i64;
            let mut max_uniq_out = 0_i64;
            assert_eq!(
                SparseCore_GetMaxIdsAndUniques(
                    c"".as_ptr(),
                    16,
                    32,
                    ptr::addr_of_mut!(max_ids_out),
                    ptr::addr_of_mut!(max_uniq_out),
                    st_dist,
                ),
                -1
            );

            // TpuEmbeddingEngine error & multi-descriptor branches
            let mut part_bad = TpuEmbeddingEngine_ExecutePartitioner_Params {
                struct_size: size_of::<TpuEmbeddingEngine_ExecutePartitioner_Params>(),
                priv_data: ptr::null_mut(),
                tpu_embedding_config_bytes: c"".as_ptr(),
                tpu_embedding_config_size: 0,
                common_config_string_size: ptr::null_mut(),
                common_config_string: ptr::null_mut(),
                status: st_dist,
            };
            assert_eq!(
                TpuEmbeddingEngine_ExecutePartitioner(ptr::addr_of_mut!(part_bad)),
                -1
            );

            let mut part_ok_ptr: *mut c_char = ptr::null_mut();
            let mut part_ok_len: usize = 0;
            let valid_emb_cfg = b"table:lookup_tbl:1024:64";
            let mut part_reg = TpuEmbeddingEngine_ExecutePartitioner_Params {
                struct_size: size_of::<TpuEmbeddingEngine_ExecutePartitioner_Params>(),
                priv_data: ptr::null_mut(),
                tpu_embedding_config_bytes: valid_emb_cfg.as_ptr().cast(),
                tpu_embedding_config_size: valid_emb_cfg.len(),
                common_config_string_size: ptr::addr_of_mut!(part_ok_len),
                common_config_string: ptr::addr_of_mut!(part_ok_ptr),
                status: st_dist,
            };
            assert_eq!(
                TpuEmbeddingEngine_ExecutePartitioner(ptr::addr_of_mut!(part_reg)),
                0
            );
            TpuConfigurationApi_FreeCharArray(part_ok_ptr);

            // Registered table lookup branch in SparseCore_GetMaxIdsAndUniques (`registered_vocab > 0`)
            assert!(
                SparseCore_GetMaxIdsAndUniques(
                    c"named_table".as_ptr(),
                    16,
                    32,
                    ptr::addr_of_mut!(max_ids_out),
                    ptr::addr_of_mut!(max_uniq_out),
                    st_dist,
                ) > 0
            );

            let mut mem_bad = TpuEmbeddingEngine_ConfigureMemory_Params {
                struct_size: size_of::<TpuEmbeddingEngine_ConfigureMemory_Params>(),
                priv_data: ptr::null_mut(),
                num_inputs: 0,
                pad: 0,
                common_config_string: c"".as_ptr(),
                common_config_string_size: 0,
                task_host_config_size: ptr::null_mut(),
                task_host_config: ptr::null_mut(),
                status: st_dist,
            };
            assert_eq!(
                TpuEmbeddingEngine_ConfigureMemory(ptr::addr_of_mut!(mem_bad)),
                -1
            );

            let mut mem_cfg_ptr: *mut c_char = ptr::null_mut();
            let mut mem_cfg_len: usize = 0;
            let mut mem_ok = TpuEmbeddingEngine_ConfigureMemory_Params {
                struct_size: size_of::<TpuEmbeddingEngine_ConfigureMemory_Params>(),
                priv_data: ptr::null_mut(),
                num_inputs: 2,
                pad: 0,
                common_config_string: valid_emb_cfg.as_ptr().cast(),
                common_config_string_size: valid_emb_cfg.len(),
                task_host_config_size: ptr::addr_of_mut!(mem_cfg_len),
                task_host_config: ptr::addr_of_mut!(mem_cfg_ptr),
                status: st_dist,
            };
            assert_eq!(
                TpuEmbeddingEngine_ConfigureMemory(ptr::addr_of_mut!(mem_ok)),
                0
            );

            // CollateMemory branches: null array, null bytes with size > 0, empty/valid slices, corrupt proto
            let mut merged_ptr: *mut c_char = ptr::null_mut();
            let mut merged_len: usize = 0;
            let mut col_null_arr = TpuEmbeddingEngine_CollateMemory_Params {
                struct_size: size_of::<TpuEmbeddingEngine_CollateMemory_Params>(),
                priv_data: ptr::null_mut(),
                memory_configs_size: 1,
                memory_configs: ptr::null(),
                collated_size: ptr::addr_of_mut!(merged_len),
                merged_memory_config: ptr::addr_of_mut!(merged_ptr),
                status: st_dist,
            };
            assert_eq!(
                TpuEmbeddingEngine_CollateMemory(ptr::addr_of_mut!(col_null_arr)),
                -1
            );

            let bad_desc = [TpuSerializedProto {
                bytes: ptr::null_mut(),
                size: 4,
            }];
            col_null_arr.memory_configs = bad_desc.as_ptr();
            assert_eq!(
                TpuEmbeddingEngine_CollateMemory(ptr::addr_of_mut!(col_null_arr)),
                -1
            );

            let mut corrupt_bytes = *b"\xff\xff\xff\xff\xff\xff\xff\xff\xff\xff\x01";
            let empty_and_corrupt = [
                TpuSerializedProto {
                    bytes: ptr::null_mut(),
                    size: 0,
                },
                TpuSerializedProto {
                    bytes: mem_cfg_ptr,
                    size: 0,
                },
                TpuSerializedProto {
                    bytes: corrupt_bytes.as_mut_ptr().cast(),
                    size: corrupt_bytes.len(),
                },
            ];
            col_null_arr.memory_configs = empty_and_corrupt.as_ptr();
            col_null_arr.memory_configs_size = empty_and_corrupt.len();
            assert_eq!(
                TpuEmbeddingEngine_CollateMemory(ptr::addr_of_mut!(col_null_arr)),
                -1
            );

            let valid_descs = [TpuSerializedProto {
                bytes: mem_cfg_ptr,
                size: mem_cfg_len,
            }];
            col_null_arr.memory_configs = valid_descs.as_ptr();
            col_null_arr.memory_configs_size = valid_descs.len();
            assert_eq!(
                TpuEmbeddingEngine_CollateMemory(ptr::addr_of_mut!(col_null_arr)),
                0
            );
            assert!(merged_len > 0);
            TpuConfigurationApi_FreeCharArray(merged_ptr);
            TpuConfigurationApi_FreeCharArray(mem_cfg_ptr);

            // ConfigureHost & ConnectHosts branches
            let mut host_bad = TpuEmbeddingEngine_ConfigureHost_Params {
                struct_size: size_of::<TpuEmbeddingEngine_ConfigureHost_Params>(),
                priv_data: ptr::null_mut(),
                num_inputs: 0,
                pad: 0,
                common_config_string: c"".as_ptr(),
                common_config_string_size: 0,
                task_host_config: ptr::null(),
                task_host_config_size: 0,
                tpu_embedding_config_bytes: ptr::null(),
                tpu_embedding_config_size: 0,
                network_config_size: ptr::null_mut(),
                network_config: ptr::null_mut(),
                status: st_dist,
            };
            assert_eq!(
                TpuEmbeddingEngine_ConfigureHost(ptr::addr_of_mut!(host_bad)),
                -1
            );

            let mut host_cfg_ptr: *mut c_char = ptr::null_mut();
            let mut host_cfg_len: usize = 0;
            let mut host_ok = TpuEmbeddingEngine_ConfigureHost_Params {
                struct_size: size_of::<TpuEmbeddingEngine_ConfigureHost_Params>(),
                priv_data: ptr::null_mut(),
                num_inputs: 1,
                pad: 0,
                common_config_string: valid_emb_cfg.as_ptr().cast(),
                common_config_string_size: valid_emb_cfg.len(),
                task_host_config: ptr::null(),
                task_host_config_size: 0,
                tpu_embedding_config_bytes: valid_emb_cfg.as_ptr().cast(),
                tpu_embedding_config_size: valid_emb_cfg.len(),
                network_config_size: ptr::addr_of_mut!(host_cfg_len),
                network_config: ptr::addr_of_mut!(host_cfg_ptr),
                status: st_dist,
            };
            assert_eq!(
                TpuEmbeddingEngine_ConfigureHost(ptr::addr_of_mut!(host_ok)),
                0
            );

            let mut conn_params = TpuEmbeddingEngine_ConnectHosts_Params {
                struct_size: size_of::<TpuEmbeddingEngine_ConnectHosts_Params>(),
                priv_data: ptr::null_mut(),
                network_configs: ptr::null(),
                network_configs_size: 1,
                status: st_dist,
            };
            assert_eq!(
                TpuEmbeddingEngine_ConnectHosts(ptr::addr_of_mut!(conn_params)),
                -1
            );
            conn_params.network_configs = bad_desc.as_ptr();
            assert_eq!(
                TpuEmbeddingEngine_ConnectHosts(ptr::addr_of_mut!(conn_params)),
                -1
            );
            let mut bad_utf8_buf = *b"\xff\xfe";
            let bad_utf8_host = [
                TpuSerializedProto {
                    bytes: ptr::null_mut(),
                    size: 0,
                },
                TpuSerializedProto {
                    bytes: host_cfg_ptr,
                    size: 0,
                },
                TpuSerializedProto {
                    bytes: bad_utf8_buf.as_mut_ptr().cast(),
                    size: 2,
                },
            ];
            conn_params.network_configs = bad_utf8_host.as_ptr();
            conn_params.network_configs_size = bad_utf8_host.len();
            assert_eq!(
                TpuEmbeddingEngine_ConnectHosts(ptr::addr_of_mut!(conn_params)),
                -1
            );
            let good_hosts = [TpuSerializedProto {
                bytes: host_cfg_ptr,
                size: host_cfg_len,
            }];
            conn_params.network_configs = good_hosts.as_ptr();
            conn_params.network_configs_size = 1;
            assert_eq!(
                TpuEmbeddingEngine_ConnectHosts(ptr::addr_of_mut!(conn_params)),
                0
            );
            TpuConfigurationApi_FreeCharArray(host_cfg_ptr);

            TpuStatus_Destroy(st_dist);

            TpuDriver_Close(drv);
            TpuDriver_Close(ptr::null_mut());
        }
    }

    #[test]
    fn test_phase5_jax_torchtpu_and_tensorflow_0_0_54_lifecycles() {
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
            assert_eq!(std::slice::from_raw_parts(shlo_cur_ptr, 3), &[1, 27, 1]);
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
                crate::pjrt_buffer_api::PJRT_Buffer_ToHostBuffer(
                    ptr::addr_of_mut!(d2h_args).cast()
                )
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
                crate::pjrt_buffer_api::PJRT_Buffer_ToHostBuffer(
                    ptr::addr_of_mut!(d2h_args).cast()
                )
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

            let neg_strides = [-4_i64, 4];
            h2d_args.byte_strides = neg_strides.as_ptr();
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
                crate::pjrt_client_api::PJRT_Client_Destroy(
                    ptr::addr_of_mut!(destroy_client).cast()
                )
                .is_null()
            );
        }
    }
}
