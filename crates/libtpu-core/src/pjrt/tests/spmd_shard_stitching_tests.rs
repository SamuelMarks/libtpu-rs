//! Exhaustive unit tests for SPMD parameter shard stitching and output extraction.
#![allow(clippy::too_many_lines)]

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;
use crate::proto::{CompileOptionsProtoExt as _, ProtoSchemaMessage as _};

#[test]
#[allow(clippy::too_many_lines, unused_qualifications)]
fn test_pjrt_spmd_shard_stitching_and_extraction_exhaustive() -> LibTpuResult<()> {
    let sim_client = PjrtCoreClient::from_simulated(&TpuInitConfig::default());
    assert_eq!(sim_client.addressable_device_indices.len(), 4);

    // Mosaic compilation_target already populated (`!is_empty()` branch)
    let mosaic_mlir = br#"module @m attributes {tpu.compilation_target = "v6e"} {
      func.func @main(%x: tensor<4xf32>) -> tensor<4xf32> {
        return %x : tensor<4xf32>
      }
    }"#;
    let m_loaded = sim_client.compile_and_load("mlir", mosaic_mlir, b"")?;
    assert_eq!(
        m_loaded
            .executable
            .program
            .mosaic_metadata
            .compilation_target,
        "v6e"
    );

    let empty_type3 = crate::proto::OpShardingProto {
        r#type: 3,
        tile_assignment_dimensions: Vec::new(),
        ..crate::proto::OpShardingProto::default()
    };
    let one_sh = Shape::new(ElementType::F32, vec![4], None, None)?;
    let _ = PjrtCoreLoadedExecutable::stitch_global_input_from_shards(
        &one_sh,
        &empty_type3,
        &[vec![1_u8; 16]],
    );
    let _ = PjrtCoreLoadedExecutable::extract_device_shard_from_global(
        &one_sh,
        &one_sh,
        &empty_type3,
        &[1_u8; 16],
        0,
    );

    let cfg_1dev = TpuInitConfig {
        chips_per_host_bounds: crate::types::ChipCoordinates::new(1, 1, 1),
        visible_devices: Some(vec![DeviceId(0)]),
        ..TpuInitConfig::default()
    };
    let sim_1 = PjrtCoreClient::from_simulated(&cfg_1dev);
    let spmd_1_src = br#"module @s1 {
      sdy.mesh @m = <["x"=2]>
      func.func @main(%x: tensor<4xf32> {mhlo.sharding = "{replicated}"}) -> tensor<4xf32> {
        return %x : tensor<4xf32>
      }
    }"#;
    let spmd_1_exe = sim_1.compile_and_load("mlir", spmd_1_src, b"")?;
    let b1 = sim_1.buffer_from_host(DeviceId(0), one_sh.clone(), &[0_u8; 16])?;
    let r1 = [&b1];
    let _ = spmd_1_exe.execute_all_devices(MemorySpaceId(0), &[&r1])?;

    let manual_spmd_src = br#"module @ms {
      sdy.mesh @m = <["x"=4]>
      func.func @main(%x: tensor<4xf32> {mhlo.sharding = "{replicated}"}) -> tensor<4xf32> {
        %0 = stablehlo.custom_call @SPMDFullToShardShape(%x) {call_target_name = "SPMDFullToShardShape", mhlo.sharding = "{manual}"} : (tensor<4xf32>) -> tensor<4xf32>
        return %0 : tensor<4xf32>
      }
    }"#;
    let manual_exe = sim_client.compile_and_load("mlir", manual_spmd_src, b"")?;
    let mb0 = sim_client.buffer_from_host(DeviceId(0), one_sh.clone(), &[0_u8; 16])?;
    let mb1 = sim_client.buffer_from_host(DeviceId(1), one_sh.clone(), &[0_u8; 16])?;
    let mb2 = sim_client.buffer_from_host(DeviceId(2), one_sh.clone(), &[0_u8; 16])?;
    let mb3 = sim_client.buffer_from_host(DeviceId(3), one_sh, &[0_u8; 16])?;
    let mr0 = [&mb0];
    let mr1 = [&mb1];
    let mr2 = [&mb2];
    let mr3 = [&mb3];
    let _ = manual_exe.execute_all_devices(MemorySpaceId(0), &[&mr0, &mr1, &mr2, &mr3])?;

    let unannotated_part_src = br"module @unsh {
      func.func @main(%x: tensor<4xf32>) -> tensor<4xf32> {
        return %x : tensor<4xf32>
      }
    }";
    let part4_opts = crate::proto::CompileOptionsProto {
        executable_build_options: Some(crate::proto::ExecutableBuildOptionsProto {
            num_partitions: 4,
            ..crate::proto::ExecutableBuildOptionsProto::default()
        }),
        ..crate::proto::CompileOptionsProto::default()
    };
    let part4_bytes = prost::Message::encode_to_vec(&part4_opts);
    let unannotated_exe =
        sim_client.compile_and_load("mlir", unannotated_part_src, &part4_bytes)?;
    let _ = unannotated_exe.execute_all_devices(MemorySpaceId(0), &[&mr0, &mr1, &mr2, &mr3])?;

    let shard_to_full_only_src = br#"module @ms_rs {
      sdy.mesh @m = <["x"=4]>
      func.func @main(%x: tensor<4xf32> {mhlo.sharding = "{replicated}"}) -> tensor<4xf32> {
        %0 = "stablehlo.reduce_scatter"(%x) ({
        ^bb0(%a: tensor<f32>, %b: tensor<f32>):
          %s = stablehlo.add %a, %b : tensor<f32>
          stablehlo.return %s : tensor<f32>
        }) {scatter_dimension = 0 : i64} : (tensor<4xf32>) -> tensor<1xf32>
        %1 = stablehlo.custom_call @SPMDShardToFullShape(%0) {call_target_name = "SPMDShardToFullShape", mhlo.sharding = "{devices=[4]<=[4]}"} : (tensor<1xf32>) -> tensor<4xf32>
        return %1 : tensor<4xf32>
      }
    }"#;
    let rs_exe = sim_client.compile_and_load("mlir", shard_to_full_only_src, b"")?;
    let rs_in = ElementType::F32.pack_from_f64_slice(&[1.0, 2.0, 3.0, 4.0]);
    let vec4_sh = Shape::new(ElementType::F32, vec![4], None, None)?;
    let scatter_buf_0 = sim_client.buffer_from_host(DeviceId(0), vec4_sh.clone(), &rs_in)?;
    let scatter_buf_1 = sim_client.buffer_from_host(DeviceId(1), vec4_sh.clone(), &rs_in)?;
    let scatter_buf_2 = sim_client.buffer_from_host(DeviceId(2), vec4_sh.clone(), &rs_in)?;
    let scatter_buf_3 = sim_client.buffer_from_host(DeviceId(3), vec4_sh, &rs_in)?;
    let scatter_args_0 = [&scatter_buf_0];
    let scatter_args_1 = [&scatter_buf_1];
    let scatter_args_2 = [&scatter_buf_2];
    let scatter_args_3 = [&scatter_buf_3];
    let rs_outs = rs_exe.execute_all_devices(
        MemorySpaceId(0),
        &[
            &scatter_args_0,
            &scatter_args_1,
            &scatter_args_2,
            &scatter_args_3,
        ],
    )?;
    let out_bytes_0 = rs_outs
        .first()
        .and_then(|row| row.first())
        .map_or_else(|| Ok(Vec::new()), PjrtCoreBuffer::to_host_bytes)?;
    let out_bytes_3 = rs_outs
        .get(3)
        .and_then(|row| row.first())
        .map_or_else(|| Ok(Vec::new()), PjrtCoreBuffer::to_host_bytes)?;
    assert_eq!(ElementType::F32.unpack_to_f64_vec(&out_bytes_0), vec![4.0]);
    assert_eq!(ElementType::F32.unpack_to_f64_vec(&out_bytes_3), vec![16.0]);

    // Non-divisible global shape [3, 4] tiled [2, 2] triggers `gc >= g_ext` padding skip
    let odd_glob_sh = Shape::new(ElementType::F32, vec![3, 4], None, None)?;
    let odd_tiled = crate::proto::OpShardingProto {
        r#type: 3,
        tile_assignment_dimensions: vec![2, 2],
        tile_assignment_devices: vec![0, 1, 2, 3],
        replicate_on_last_tile_dim: false,
        ..crate::proto::OpShardingProto::default()
    };
    let _ = PjrtCoreLoadedExecutable::stitch_global_input_from_shards(
        &odd_glob_sh,
        &odd_tiled,
        &[
            vec![1_u8; 16],
            vec![1_u8; 16],
            vec![1_u8; 16],
            vec![1_u8; 16],
        ],
    );

    // Direct unit coverage of stitch_global_input_from_shards & extract_device_shard_from_global
    let glob_sh = Shape::new(ElementType::F32, vec![4, 4], None, None)?;
    let loc_sh = Shape::new(ElementType::F32, vec![2, 2], None, None)?;
    let rep_proto = crate::proto::OpShardingProto::default();
    assert_eq!(
        PjrtCoreLoadedExecutable::stitch_global_input_from_shards(&glob_sh, &rep_proto, &[]).len(),
        0
    );
    let one_dev = vec![vec![1_u8; 64]];
    assert_eq!(
        PjrtCoreLoadedExecutable::stitch_global_input_from_shards(&glob_sh, &rep_proto, &one_dev)
            .len(),
        64
    );
    assert_eq!(
        PjrtCoreLoadedExecutable::extract_device_shard_from_global(
            &glob_sh,
            &glob_sh,
            &rep_proto,
            &[7_u8; 64],
            0
        )
        .len(),
        64
    );

    let partial_rep_proto = crate::proto::OpShardingProto {
        r#type: 3,
        tile_assignment_dimensions: vec![2, 1, 2],
        tile_assignment_devices: vec![0, 1, 2, 3],
        replicate_on_last_tile_dim: true,
        ..crate::proto::OpShardingProto::default()
    };
    let half_sh = Shape::new(ElementType::F32, vec![2, 4], None, None)?;
    let short_shards = vec![vec![1_u8; 8], Vec::new(), vec![2_u8; 32], Vec::new()];
    let stitched_partial = PjrtCoreLoadedExecutable::stitch_global_input_from_shards(
        &glob_sh,
        &partial_rep_proto,
        &short_shards,
    );
    assert_eq!(stitched_partial.len(), 64);
    assert_eq!(
        PjrtCoreLoadedExecutable::extract_device_shard_from_global(
            &glob_sh,
            &half_sh,
            &partial_rep_proto,
            &[3_u8; 16],
            99,
        )
        .len(),
        32
    );

    let tiled_2x2 = crate::proto::OpShardingProto {
        r#type: 3,
        tile_assignment_dimensions: vec![2, 2],
        tile_assignment_devices: Vec::new(),
        replicate_on_last_tile_dim: false,
        ..crate::proto::OpShardingProto::default()
    };
    let s0 = ElementType::F32.pack_from_f64_slice(&[1.0, 2.0, 5.0, 6.0]);
    let s1 = ElementType::F32.pack_from_f64_slice(&[3.0, 4.0, 7.0, 8.0]);
    let s2 = ElementType::F32.pack_from_f64_slice(&[9.0, 10.0, 13.0, 14.0]);
    let s3 = ElementType::F32.pack_from_f64_slice(&[11.0, 12.0, 15.0, 16.0]);
    let stitched_2x2 = PjrtCoreLoadedExecutable::stitch_global_input_from_shards(
        &glob_sh,
        &tiled_2x2,
        &[s0, s1, s2, s3.clone()],
    );
    let expected_glob: Vec<f64> = (1..=16).map(f64::from).collect();
    assert_eq!(
        ElementType::F32.unpack_to_f64_vec(&stitched_2x2),
        expected_glob
    );
    let extracted_s3 = PjrtCoreLoadedExecutable::extract_device_shard_from_global(
        &glob_sh,
        &loc_sh,
        &tiled_2x2,
        &stitched_2x2,
        3,
    );
    assert_eq!(extracted_s3, s3);

    // Cover padded outer/inner shard edges (`inner_t_off >= inner_g_ext`, `gc >= g_ext`, `inner_t_base + inner_l_ext > inner_g_ext`)
    // and sub-byte (`ElementType::S4`) fallback in `stitch_global_input_from_shards` & `extract_device_shard_from_global`
    let odd_glob_sh = Shape::new(ElementType::F32, vec![3, 3], None, None)?;
    let odd_loc_sh = Shape::new(ElementType::F32, vec![2, 2], None, None)?;
    let odd_tiled_4x4 = crate::proto::OpShardingProto {
        r#type: 3,
        tile_assignment_dimensions: vec![4, 4],
        tile_assignment_devices: (0..16).collect(),
        replicate_on_last_tile_dim: false,
        ..crate::proto::OpShardingProto::default()
    };
    let odd_shards: Vec<Vec<u8>> = (0..16).map(|_| vec![1_u8; 16]).collect();
    let odd_stitched = PjrtCoreLoadedExecutable::stitch_global_input_from_shards(
        &odd_glob_sh,
        &odd_tiled_4x4,
        &odd_shards,
    );
    assert_eq!(odd_stitched.len(), 36);
    let odd_ext = PjrtCoreLoadedExecutable::extract_device_shard_from_global(
        &odd_glob_sh,
        &odd_loc_sh,
        &tiled_2x2,
        &odd_stitched,
        3,
    );
    assert_eq!(odd_ext.len(), 16);

    let s4_glob_sh = Shape::new(ElementType::S4, vec![3, 4], None, None)?;
    let s4_loc_sh = Shape::new(ElementType::S4, vec![2, 2], None, None)?;
    let s4_stitched = PjrtCoreLoadedExecutable::stitch_global_input_from_shards(
        &s4_glob_sh,
        &odd_tiled,
        &[
            vec![0x12_u8; 2],
            vec![0x34; 2],
            vec![0x56; 2],
            vec![0x71; 2],
        ],
    );
    let s4_ext = PjrtCoreLoadedExecutable::extract_device_shard_from_global(
        &s4_glob_sh,
        &s4_loc_sh,
        &odd_tiled,
        &s4_stitched,
        3,
    );
    assert_ne!(s4_ext.len(), 0);

    // Rank-0 scalar shape under type=3 sharding (`rank > 0` false branch)
    let scalar_sh = Shape::new(ElementType::F32, Vec::new(), None, None)?;
    let scalar_stitched = PjrtCoreLoadedExecutable::stitch_global_input_from_shards(
        &scalar_sh,
        &odd_tiled,
        &[vec![0_u8; 4]],
    );
    assert_eq!(scalar_stitched.len(), 4);
    let scalar_ext = PjrtCoreLoadedExecutable::extract_device_shard_from_global(
        &scalar_sh,
        &scalar_sh,
        &odd_tiled,
        &scalar_stitched,
        0,
    );
    assert_eq!(scalar_ext.len(), 4);

    // Full auto-SPMD execute_all_devices (live buffers, empty row, deleted buffer error)
    let spmd_mlir = br#"module @spmd {
      sdy.mesh @m = <["x"=4]>
      func.func @main(%x: tensor<4x2xf32> {mhlo.sharding = "{devices=[4,1]<=[4]}"}) -> (tensor<4x2xf32> {mhlo.sharding = "{devices=[4,1]<=[4]}"}) {
        %0 = stablehlo.add %x, %x : tensor<4x2xf32>
        return %0 : tensor<4x2xf32>
      }
    }"#;
    let spmd_loaded = sim_client.compile_and_load("mlir", spmd_mlir, b"")?;
    let row_sh = Shape::new(ElementType::F32, vec![1, 2], None, None)?;
    let d0 = sim_client.buffer_from_host(
        DeviceId(0),
        row_sh.clone(),
        &ElementType::F32.pack_from_f64_slice(&[1.0, 2.0]),
    )?;
    let d1 = sim_client.buffer_from_host(
        DeviceId(1),
        row_sh.clone(),
        &ElementType::F32.pack_from_f64_slice(&[3.0, 4.0]),
    )?;
    let d2 = sim_client.buffer_from_host(
        DeviceId(2),
        row_sh.clone(),
        &ElementType::F32.pack_from_f64_slice(&[5.0, 6.0]),
    )?;
    let d3 = sim_client.buffer_from_host(
        DeviceId(3),
        row_sh,
        &ElementType::F32.pack_from_f64_slice(&[7.0, 8.0]),
    )?;
    let s_r0 = [&d0];
    let s_r1 = [&d1];
    let s_r2 = [&d2];
    let s_r3 = [&d3];
    let outs_ok =
        spmd_loaded.execute_all_devices(MemorySpaceId(0), &[&s_r0, &s_r1, &s_r2, &s_r3])?;
    assert_eq!(outs_ok.len(), 4);

    // Missing input row (`else { p_vec.push(Vec::new()) }`)
    let empty_row: [&PjrtCoreBuffer; 0] = [];
    let outs_sparse = spmd_loaded.execute_all_devices(MemorySpaceId(0), &[&s_r0, &empty_row])?;
    assert_eq!(outs_sparse.len(), 4);

    // Deleted buffer in auto-SPMD returns BufferDeleted
    d0.delete()?;
    assert!(matches!(
        spmd_loaded.execute_all_devices(MemorySpaceId(0), &[&s_r0, &s_r1, &s_r2, &s_r3]),
        Err(LibTpuError::BufferDeleted { .. })
    ));

    // In-graph `SPMDFullToShardShape` + `SPMDShardToFullShape` roundtrip across 4 devices,
    // plus non-zero-axis `AllGather` / `ReduceScatter` and `PartitionId` / `ReplicaId`.
    let manual_ingraph_mlir = br#"module @manual_ingraph attributes {mhlo.num_partitions = 4 : i32, mhlo.num_replicas = 1 : i32} {
      func.func @main(%w: tensor<2xf32>) -> (tensor<1x2xf32>, tensor<f32>) {
        %full = stablehlo.constant dense<[[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0]]> : tensor<4x2xf32>
        %s = stablehlo.custom_call @SPMDFullToShardShape(%full) {call_target_name = "SPMDFullToShardShape", mhlo.sharding = "{manual}"} : (tensor<4x2xf32>) -> tensor<1x2xf32>
        %wb = stablehlo.broadcast_in_dim %w, dims = [1] : (tensor<2xf32>) -> tensor<1x2xf32>
        %loc = stablehlo.add %s, %wb : tensor<1x2xf32>
        %stitched = stablehlo.custom_call @SPMDShardToFullShape(%loc) {call_target_name = "SPMDShardToFullShape", mhlo.sharding = "{devices=[4,1]<=[4]}"} : (tensor<1x2xf32>) -> tensor<4x2xf32>
        %zero = stablehlo.constant dense<0.0> : tensor<f32>
        %sum = stablehlo.reduce(%stitched init: %zero) applies stablehlo.add across dimensions = [0, 1] : (tensor<4x2xf32>, tensor<f32>) -> tensor<f32>
        return %stitched, %sum : tensor<1x2xf32>, tensor<f32>
      }
    }"#;
    let manual_loaded = sim_client.compile_and_load("mlir", manual_ingraph_mlir, b"")?;
    let w_sh = Shape::new(ElementType::F32, vec![2], None, None)?;
    let w_bytes = ElementType::F32.pack_from_f64_slice(&[10.0, 20.0]);
    let w0 = sim_client.buffer_from_host(DeviceId(0), w_sh.clone(), &w_bytes)?;
    let w1 = sim_client.buffer_from_host(DeviceId(1), w_sh.clone(), &w_bytes)?;
    let w2 = sim_client.buffer_from_host(DeviceId(2), w_sh.clone(), &w_bytes)?;
    let w3 = sim_client.buffer_from_host(DeviceId(3), w_sh, &w_bytes)?;
    let mw0 = [&w0];
    let mw1 = [&w1];
    let mw2 = [&w2];
    let mw3 = [&w3];
    let manual_outs =
        manual_loaded.execute_all_devices(MemorySpaceId(0), &[&mw0, &mw1, &mw2, &mw3])?;
    assert_eq!(manual_outs.len(), 4);
    // Device 2's local shard must be `[5+10, 6+20] = [15.0, 26.0]`, and scalar sum = `36 + 4*(10+20) = 156.0`.
    if let Some(dev2) = manual_outs.get(2)
        && let (Some(b_shard), Some(b_sum)) = (dev2.first(), dev2.get(1))
    {
        assert_eq!(
            ElementType::F32.unpack_to_f64_vec(&b_shard.to_host_bytes()?),
            vec![15.0, 26.0]
        );
        assert_eq!(
            ElementType::F32.unpack_to_f64_vec(&b_sum.to_host_bytes()?),
            vec![156.0]
        );
    }

    // Cover `resolve_spmd_manual_sharding_proto` partial replication (`n_i64 > prod`)
    let sub_glob = Shape::new(ElementType::F32, vec![4, 2], None, None)?;
    let sub_loc = Shape::new(ElementType::F32, vec![2, 2], None, None)?;
    let sub_proto = PjrtCoreLoadedExecutable::resolve_spmd_manual_sharding_proto(
        "{manual}", &sub_glob, &sub_loc, 4,
    );
    assert!(sub_proto.replicate_on_last_tile_dim);
    assert_eq!(sub_proto.tile_assignment_dimensions, vec![2, 1, 2]);

    // Cover `PartitionId`, `ReplicaId`, and `concat_dim = 1` `AllGather` / `ReduceScatter` (F32 & F64)
    let pid_out = crate::hal::SpmdCollectiveRendezvousEngine::execute_rendezvous(
        crate::compiler::TpuOpCode::PartitionId,
        ElementType::U32,
        &[vec![0; 4], vec![0; 4], vec![0; 4], vec![0; 4]],
        &crate::compiler::InstructionAttrs::default(),
    );
    assert_eq!(
        pid_out
            .iter()
            .map(|b| ElementType::U32.unpack_to_f64_vec(b))
            .collect::<Vec<_>>(),
        vec![vec![0.0], vec![1.0], vec![2.0], vec![3.0]]
    );
    let ag_in_sh = Shape::new(ElementType::F32, vec![2, 1], None, None)?;
    let mut ag_attrs = crate::compiler::InstructionAttrs {
        input_shapes: vec![ag_in_sh],
        concat_dim: 1,
        ..crate::compiler::InstructionAttrs::default()
    };
    let gather_left_f32 = ElementType::F32.pack_from_f64_slice(&[1.0, 3.0]);
    let gather_right_f32 = ElementType::F32.pack_from_f64_slice(&[2.0, 4.0]);
    let gathered_f32 = crate::hal::SpmdCollectiveRendezvousEngine::execute_rendezvous(
        crate::compiler::TpuOpCode::AllGather,
        ElementType::F32,
        &[gather_left_f32, gather_right_f32],
        &ag_attrs,
    );
    assert_eq!(
        gathered_f32
            .first()
            .map(|b| ElementType::F32.unpack_to_f64_vec(b))
            .unwrap_or_default(),
        vec![1.0, 2.0, 3.0, 4.0]
    );
    ag_attrs.input_shapes = vec![Shape::new(ElementType::F32, vec![2, 2], None, None)?];
    let scatter_left_f32 = ElementType::F32.pack_from_f64_slice(&[1.0, 2.0, 3.0, 4.0]);
    let scatter_right_f32 = ElementType::F32.pack_from_f64_slice(&[10.0, 20.0, 30.0, 40.0]);
    let scattered_f32 = crate::hal::SpmdCollectiveRendezvousEngine::execute_rendezvous(
        crate::compiler::TpuOpCode::ReduceScatter,
        ElementType::F32,
        &[scatter_left_f32, scatter_right_f32],
        &ag_attrs,
    );
    assert_eq!(
        scattered_f32
            .get(1)
            .map(|b| ElementType::F32.unpack_to_f64_vec(b))
            .unwrap_or_default(),
        vec![22.0, 44.0]
    );
    ag_attrs.input_shapes = vec![Shape::new(ElementType::F64, vec![2, 1], None, None)?];
    let gather_left_f64 = ElementType::F64.pack_from_f64_slice(&[1.0, 3.0]);
    let gather_right_f64 = ElementType::F64.pack_from_f64_slice(&[2.0, 4.0]);
    let gathered_f64 = crate::hal::SpmdCollectiveRendezvousEngine::execute_rendezvous(
        crate::compiler::TpuOpCode::AllGather,
        ElementType::F64,
        &[gather_left_f64, gather_right_f64],
        &ag_attrs,
    );
    assert_eq!(
        gathered_f64
            .first()
            .map(|b| ElementType::F64.unpack_to_f64_vec(b))
            .unwrap_or_default(),
        vec![1.0, 2.0, 3.0, 4.0]
    );
    ag_attrs.input_shapes = vec![Shape::new(ElementType::F64, vec![2, 2], None, None)?];
    let scatter_left_f64 = ElementType::F64.pack_from_f64_slice(&[1.0, 2.0, 3.0, 4.0]);
    let scatter_right_f64 = ElementType::F64.pack_from_f64_slice(&[10.0, 20.0, 30.0, 40.0]);
    let scattered_f64 = crate::hal::SpmdCollectiveRendezvousEngine::execute_rendezvous(
        crate::compiler::TpuOpCode::ReduceScatter,
        ElementType::F64,
        &[scatter_left_f64, scatter_right_f64],
        &ag_attrs,
    );
    assert_eq!(
        scattered_f64
            .get(1)
            .map(|b| ElementType::F64.unpack_to_f64_vec(b))
            .unwrap_or_default(),
        vec![22.0, 44.0]
    );

    // Additional edge branches across eval.rs dimension-aware collectives & pjrt.rs SPMD manual execution
    let mut oob_attrs = ag_attrs.clone();
    oob_attrs.concat_dim = 5;
    let _ = crate::hal::SpmdCollectiveRendezvousEngine::execute_rendezvous(
        crate::compiler::TpuOpCode::AllGather,
        ElementType::F32,
        &[vec![0_u8; 8], vec![0_u8; 8]],
        &oob_attrs,
    );
    let _ = crate::hal::SpmdCollectiveRendezvousEngine::execute_rendezvous(
        crate::compiler::TpuOpCode::AllGather,
        ElementType::U8,
        &[Vec::new(), Vec::new()],
        &ag_attrs,
    );
    let _ = crate::hal::SpmdCollectiveRendezvousEngine::execute_rendezvous(
        crate::compiler::TpuOpCode::AllGather,
        ElementType::U8,
        &[vec![1_u8, 2, 3], vec![4_u8, 5, 6]],
        &ag_attrs,
    );
    let _ = crate::hal::SpmdCollectiveRendezvousEngine::execute_rendezvous(
        crate::compiler::TpuOpCode::ReduceScatter,
        ElementType::U8,
        &[Vec::new(), Vec::new()],
        &ag_attrs,
    );
    let _ = crate::hal::SpmdCollectiveRendezvousEngine::execute_rendezvous(
        crate::compiler::TpuOpCode::ReduceScatter,
        ElementType::U8,
        &[vec![1_u8, 2, 3], vec![1_u8, 2, 3]],
        &ag_attrs,
    );

    let sh_scalar = Shape::new(ElementType::F32, Vec::new(), None, None)?;
    let sh_zero_1d = Shape::new(ElementType::F32, vec![0], None, None)?;
    let sh_2 = Shape::new(ElementType::F32, vec![2], None, None)?;
    let sh_4 = Shape::new(ElementType::F32, vec![4], None, None)?;
    let sh_2x2 = Shape::new(ElementType::F32, vec![2, 2], None, None)?;
    assert_eq!(
        PjrtCoreLoadedExecutable::resolve_spmd_manual_sharding_proto("", &sh_2x2, &sh_2, 2).r#type,
        0
    );
    assert_eq!(
        PjrtCoreLoadedExecutable::resolve_spmd_manual_sharding_proto("", &sh_scalar, &sh_scalar, 2)
            .r#type,
        0
    );
    assert_eq!(
        PjrtCoreLoadedExecutable::resolve_spmd_manual_sharding_proto("", &sh_2, &sh_zero_1d, 2)
            .r#type,
        0
    );
    assert_eq!(
        PjrtCoreLoadedExecutable::resolve_spmd_manual_sharding_proto("", &sh_2, &sh_2, 2).r#type,
        0
    );
    assert!(
        !PjrtCoreLoadedExecutable::resolve_spmd_manual_sharding_proto("", &sh_4, &sh_2, 3)
            .replicate_on_last_tile_dim
    );

    // Exercise fallback closures and guard branches in `execute_all_devices`
    let mut edge_loaded = sim_client.compile_and_load(
        "mlir",
        br"module @m { func.func @main(%x: tensor<2xf32>) -> tensor<f32> { %0 = stablehlo.replica_id : tensor<ui32> %1 = stablehlo.constant dense<1.0> : tensor<f32> return %1 : tensor<f32> } }",
        b"",
    )?;
    let edge_prog = &mut edge_loaded.executable.program;
    edge_prog.output_shapes = vec![sh_scalar.clone()];
    edge_prog.global_output_shapes.clear();
    edge_prog.output_slots = vec![6];
    edge_prog.instruction_bundles = vec![
        crate::compiler::TpuInstructionBundle {
            pc_offset: 0,
            opcode: crate::compiler::TpuOpCode::Identity,
            operand_slots: vec![0],
            output_slot: 1,
            sync_flag_id: 1,
            attrs: crate::compiler::InstructionAttrs {
                custom_call_target: String::from("SPMDFullToShardShape"),
                output_shape: None,
                ..crate::compiler::InstructionAttrs::default()
            },
        },
        crate::compiler::TpuInstructionBundle {
            pc_offset: 1,
            opcode: crate::compiler::TpuOpCode::Identity,
            operand_slots: vec![0],
            output_slot: 2,
            sync_flag_id: 2,
            attrs: crate::compiler::InstructionAttrs {
                custom_call_target: String::from("SPMDFullToShardShape"),
                output_shape: Some(sh_zero_1d),
                ..crate::compiler::InstructionAttrs::default()
            },
        },
        crate::compiler::TpuInstructionBundle {
            pc_offset: 2,
            opcode: crate::compiler::TpuOpCode::Identity,
            operand_slots: vec![0],
            output_slot: 3,
            sync_flag_id: 3,
            attrs: crate::compiler::InstructionAttrs {
                custom_call_target: String::from("SPMDFullToShardShape"),
                input_shapes: Vec::new(),
                output_shape: Some(sh_scalar),
                ..crate::compiler::InstructionAttrs::default()
            },
        },
        crate::compiler::TpuInstructionBundle {
            pc_offset: 3,
            opcode: crate::compiler::TpuOpCode::Identity,
            operand_slots: vec![0],
            output_slot: 4,
            sync_flag_id: 4,
            attrs: crate::compiler::InstructionAttrs {
                custom_call_target: String::from("SPMDFullToShardShape"),
                input_shapes: Vec::new(),
                output_shape: Some(Shape::new(ElementType::F32, vec![1], None, None)?),
                ..crate::compiler::InstructionAttrs::default()
            },
        },
        crate::compiler::TpuInstructionBundle {
            pc_offset: 4,
            opcode: crate::compiler::TpuOpCode::Identity,
            operand_slots: vec![4],
            output_slot: 5,
            sync_flag_id: 5,
            attrs: crate::compiler::InstructionAttrs {
                custom_call_target: String::from("SPMDShardToFullShape"),
                input_shapes: Vec::new(),
                output_shape: Some(sh_4),
                ..crate::compiler::InstructionAttrs::default()
            },
        },
        crate::compiler::TpuInstructionBundle {
            pc_offset: 5,
            opcode: crate::compiler::TpuOpCode::Identity,
            operand_slots: vec![0],
            output_slot: 6,
            sync_flag_id: 6,
            attrs: crate::compiler::InstructionAttrs {
                custom_call_target: String::from("SPMDShardToFullShape"),
                output_shape: None,
                ..crate::compiler::InstructionAttrs::default()
            },
        },
        crate::compiler::TpuInstructionBundle {
            pc_offset: 6,
            opcode: crate::compiler::TpuOpCode::Identity,
            operand_slots: vec![9],
            output_slot: 7,
            sync_flag_id: 7,
            attrs: crate::compiler::InstructionAttrs {
                custom_call_target: String::from("SPMDShardToFullShape"),
                output_shape: Some(sh_2.clone()),
                ..crate::compiler::InstructionAttrs::default()
            },
        },
        crate::compiler::TpuInstructionBundle {
            pc_offset: 7,
            opcode: crate::compiler::TpuOpCode::Identity,
            operand_slots: vec![0],
            output_slot: 1,
            sync_flag_id: 8,
            attrs: crate::compiler::InstructionAttrs {
                custom_call_target: String::from("SPMDShardToFullShape"),
                output_shape: Some(sh_2.clone()),
                ..crate::compiler::InstructionAttrs::default()
            },
        },
    ];
    let eb0 = sim_client.buffer_from_host(DeviceId(0), sh_2.clone(), &[0_u8; 8])?;
    let eb1 = sim_client.buffer_from_host(DeviceId(1), sh_2.clone(), &[0_u8; 8])?;
    let eb2 = sim_client.buffer_from_host(DeviceId(2), sh_2.clone(), &[0_u8; 8])?;
    let eb3 = sim_client.buffer_from_host(DeviceId(3), sh_2, &[0_u8; 8])?;
    let s0 = [&eb0];
    let s1 = [&eb1];
    let s2 = [&eb2];
    let s3 = [&eb3];
    let edge_outs = edge_loaded.execute_all_devices(MemorySpaceId(0), &[&s0, &s1, &s2, &s3])?;
    assert_eq!(edge_outs.len(), 4);
    let edge_outs_hit = edge_loaded.execute_all_devices(MemorySpaceId(0), &[&s0, &s1, &s2, &s3])?;
    assert_eq!(edge_outs_hit.len(), 4);
    let edge_outs_miss =
        edge_loaded.execute_all_devices(MemorySpaceId(0), &[&s1, &s0, &s2, &s3])?;
    assert_eq!(edge_outs_miss.len(), 4);
    edge_loaded.delete();

    // Exercise `?` error propagation on `allocate_device_memory` (`DeviceNotFound`) inside `explicit_parameter_shardings` `execute_all_devices`
    let mut oom_loaded = sim_client.compile_and_load(
        "mlir",
        br#"module @oom { func.func @main(%x: tensor<4xf32> {mhlo.sharding = "{devices=[4]<=[4]}"}) -> tensor<4xf32> { return %x : tensor<4xf32> } }"#,
        b"",
    )?;
    oom_loaded.executable.program.num_partitions = 4;
    oom_loaded.addressable_devices =
        vec![DeviceId(99), DeviceId(100), DeviceId(101), DeviceId(102)];
    assert!(
        oom_loaded
            .execute_all_devices(MemorySpaceId(0), &[&s0, &s1, &s2, &s3])
            .is_err()
    );

    // Cover remaining `PjrtCoreBuffer`, `SpmdDeviceWorkerPool`, and buffer donation branches:
    let pool_def = SpmdDeviceWorkerPool::default();
    assert_eq!(pool_def.current_epoch().0, 0);
    let single_shard_hits = AtomicU64::new(0);
    pool_def.execute_device_shards(1, |_| {
        single_shard_hits.fetch_add(1, Ordering::Relaxed);
    });
    assert_eq!(single_shard_hits.load(Ordering::Relaxed), 1);

    // Phase 6 §9.1: Verify `SenseReversingCollectiveBarrier` single-thread & multi-thread sense handoffs!
    let sr_barrier = Arc::new(SenseReversingCollectiveBarrier::default());
    assert_eq!(sr_barrier.wait(1), 1);
    let sr_multi = Arc::new(SenseReversingCollectiveBarrier::new());
    pool_def.execute_device_shards(4, |dev_idx| {
        if dev_idx == 3 {
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
        let g1 = sr_multi.wait(4);
        let g2 = sr_multi.wait(4);
        assert_eq!((g1, g2), (1, 2));
    });

    let sh_f32_4 = Shape::new(ElementType::F32, vec![4], None, None)?;
    let sh_f32_8 = Shape::new(ElementType::F32, vec![8], None, None)?;
    let buf_short = sim_client.buffer_from_host(DeviceId(0), sh_f32_4.clone(), &[1_u8; 16])?;
    buf_short.cache_inline_small_bytes(&[2_u8; 4]);
    let mut partial_dst = [0_u8; 4];
    assert_eq!(buf_short.read_into_host_slice(&mut [])?, 0);
    assert_eq!(buf_short.read_into_host_slice(&mut partial_dst)?, 4);
    buf_short.clear_inline_small_bytes();
    assert_eq!(buf_short.read_into_host_slice(&mut partial_dst)?, 4);
    assert!(!buf_short.has_inline_small_bytes());

    // `validate_for_donation` & `claim_donated_storage_in_place` conflict branches
    assert!(
        buf_short
            .validate_for_donation("don_test", 0, 0, ByteSize(9999), true)
            .is_err()
    );
    let _ = buf_short.inc_external_ref();
    assert!(
        buf_short
            .validate_for_donation("don_test", 0, 0, sh_f32_4.on_device_byte_size(), true)
            .is_err()
    );
    assert!(!buf_short.validate_for_donation(
        "don_test",
        0,
        0,
        sh_f32_4.on_device_byte_size(),
        false,
    )?);
    let _ = buf_short.dec_external_ref();
    buf_short.delete()?;
    assert!(buf_short.read_into_host_slice(&mut partial_dst).is_err());
    assert!(
        buf_short
            .validate_for_donation("don_test", 0, 0, sh_f32_4.on_device_byte_size(), false)
            .is_err()
    );
    assert!(
        buf_short
            .claim_donated_storage_in_place("don_test", 0, 0)
            .is_err()
    );

    // `resolve_device_donation_plan` duplicate-input conflict, `non_donatable_input_indices`, short inputs,
    // `execute_on_device_with_host_io_and_options` donation, `explicit_parameter_shardings` donation, and collective SPMD donation:
    let mut don_exec = sim_client.compile_and_load(
        "mlir",
        br"module @don2 { func.func @main(%a: tensor<4xf32> {tf.aliasing_output = 0 : i32}, %b: tensor<4xf32> {tf.aliasing_output = 1 : i32}) -> (tensor<4xf32>, tensor<4xf32>) { return %a, %b : tensor<4xf32>, tensor<4xf32> } }",
        b"",
    )?;
    let dup_buf = sim_client.buffer_from_host(DeviceId(0), sh_f32_4.clone(), &[0_u8; 16])?;
    assert!(
        don_exec
            .resolve_device_donation_plan(DeviceId(0), &[], &[])
            .is_ok()
    );
    assert!(
        don_exec
            .resolve_device_donation_plan(DeviceId(0), &[&dup_buf, &dup_buf], &[0, 1])
            .is_ok()
    );
    assert!(
        don_exec
            .resolve_device_donation_plan(DeviceId(0), &[&dup_buf, &dup_buf], &[])
            .is_err()
    );

    // Host-I/O execution with buffer donation (`1444-1448`)
    let hio_b0 = sim_client.buffer_from_host(DeviceId(0), sh_f32_4.clone(), &[3_u8; 16])?;
    let hio_b1 = sim_client.buffer_from_host(DeviceId(0), sh_f32_4.clone(), &[4_u8; 16])?;
    let hio_outs = don_exec.execute_on_device_with_host_io_and_options(
        DeviceId(0),
        MemorySpaceId(0),
        &[&hio_b0, &hio_b1],
        &[],
        |_, _| Ok(()),
        |_| Ok(vec![0_u8; 16]),
    )?;
    assert_eq!(hio_outs.len(), 2);
    assert!(hio_b0.is_deleted());
    assert!(hio_b1.is_deleted());

    // Single-device `execute_all_devices_with_options` (`num_devs <= 1`, `1884-1894`)
    don_exec.addressable_devices = vec![DeviceId(0)];
    let sd_b0 = sim_client.buffer_from_host(DeviceId(0), sh_f32_4.clone(), &[1_u8; 16])?;
    let sd_b1 = sim_client.buffer_from_host(DeviceId(0), sh_f32_4.clone(), &[2_u8; 16])?;
    let sd_row = [&sd_b0, &sd_b1];
    let sd_outs = don_exec.execute_all_devices_with_options(MemorySpaceId(0), &[&sd_row], &[])?;
    assert_eq!(sd_outs.len(), 1);

    // `explicit_parameter_shardings` multi-device SPMD with donation (`1832-1841`)
    let mut sharded_don = sim_client.compile_and_load(
        "mlir",
        br#"module @sdon { func.func @main(%x: tensor<8xf32> {mhlo.sharding = "{devices=[4]<=[4]}", tf.aliasing_output = 0 : i32}) -> (tensor<8xf32> {mhlo.sharding = "{devices=[4]<=[4]}"}) { return %x : tensor<8xf32> } }"#,
        b"",
    )?;
    sharded_don.executable.program.num_partitions = 4;
    let sh_f32_2 = Shape::new(ElementType::F32, vec![2], None, None)?;
    let sb0 = sim_client.buffer_from_host(DeviceId(0), sh_f32_2.clone(), &[1_u8; 8])?;
    let sb1 = sim_client.buffer_from_host(DeviceId(1), sh_f32_2.clone(), &[1_u8; 8])?;
    let sb2 = sim_client.buffer_from_host(DeviceId(2), sh_f32_2.clone(), &[1_u8; 8])?;
    let sb3 = sim_client.buffer_from_host(DeviceId(3), sh_f32_2.clone(), &[1_u8; 8])?;
    let shard_row0 = [&sb0];
    let shard_row1 = [&sb1];
    let shard_row2 = [&sb2];
    let shard_row3 = [&sb3];
    let sharded_don_outs = sharded_don.execute_all_devices_with_options(
        MemorySpaceId(0),
        &[&shard_row0, &shard_row1, &shard_row2, &shard_row3],
        &[],
    )?;
    assert_eq!(sharded_don_outs.len(), 4);
    assert!(sb0.is_deleted());

    // Collective multi-device SPMD (`AllReduceSumF32`) with buffer donation (`2137-2142`)
    let coll_don = sim_client.compile_and_load(
        "mlir",
        br#"module @cdon { func.func @main(%x: tensor<4xf32> {tf.aliasing_output = 0 : i32}) -> tensor<4xf32> { %r = "stablehlo.all_reduce"(%x) ({ ^bb0(%a: tensor<f32>, %b: tensor<f32>): %s = stablehlo.add %a, %b : tensor<f32> stablehlo.return %s : tensor<f32> }) {replica_groups = dense<[[0, 1, 2, 3]]> : tensor<1x4xi64>} : (tensor<4xf32>) -> tensor<4xf32> return %r : tensor<4xf32> } }"#,
        b"",
    )?;
    let cb0 = sim_client.buffer_from_host(DeviceId(0), sh_f32_4.clone(), &[1_u8; 16])?;
    let cb1 = sim_client.buffer_from_host(DeviceId(1), sh_f32_4.clone(), &[1_u8; 16])?;
    let cb2 = sim_client.buffer_from_host(DeviceId(2), sh_f32_4.clone(), &[1_u8; 16])?;
    let cb3 = sim_client.buffer_from_host(DeviceId(3), sh_f32_4, &[1_u8; 16])?;
    let cr0 = [&cb0];
    let cr1 = [&cb1];
    let cr2 = [&cb2];
    let cr3 = [&cb3];
    let coll_outs = coll_don.execute_all_devices_with_options(
        MemorySpaceId(0),
        &[&cr0, &cr1, &cr2, &cr3],
        &[],
    )?;
    assert_eq!(coll_outs.len(), 4);
    assert!(cb0.is_deleted());

    // Exercise heavy SPMD collective span (`total_work >= 2_097_152`, `is_lightweight_spmd_span == false`)
    let heavy_coll = sim_client.compile_and_load(
        "mlir",
        br#"module @heavy_spmd_dot {
          func.func @main(%x: tensor<128x128xf32>) -> tensor<128x128xf32> {
            %0 = "stablehlo.dot_general"(%x, %x) {dot_dimension_numbers = #stablehlo.dot<lhs_contracting_dimensions = [1], rhs_contracting_dimensions = [0]>} : (tensor<128x128xf32>, tensor<128x128xf32>) -> tensor<128x128xf32>
            %1 = "stablehlo.all_reduce"(%0) ({
            ^bb0(%a: tensor<f32>, %b: tensor<f32>):
              %s = stablehlo.add %a, %b : tensor<f32>
              stablehlo.return %s : tensor<f32>
            }) {replica_groups = dense<[[0, 1, 2, 3]]> : tensor<1x4xi64>} : (tensor<128x128xf32>) -> tensor<128x128xf32>
            return %1 : tensor<128x128xf32>
          }
        }"#,
        b"",
    )?;
    let heavy_mat_shape = Shape::new(ElementType::F32, vec![128, 128], None, None)?;
    let hb_bytes = vec![0_u8; 128 * 128 * 4];
    let hb0 = sim_client.buffer_from_host(DeviceId(0), heavy_mat_shape.clone(), &hb_bytes)?;
    let hb1 = sim_client.buffer_from_host(DeviceId(1), heavy_mat_shape.clone(), &hb_bytes)?;
    let hb2 = sim_client.buffer_from_host(DeviceId(2), heavy_mat_shape.clone(), &hb_bytes)?;
    let hb3 = sim_client.buffer_from_host(DeviceId(3), heavy_mat_shape, &hb_bytes)?;
    let hr0 = [&hb0];
    let hr1 = [&hb1];
    let hr2 = [&hb2];
    let hr3 = [&hb3];
    let heavy_outs = heavy_coll.execute_all_devices(MemorySpaceId(0), &[&hr0, &hr1, &hr2, &hr3])?;
    assert_eq!(heavy_outs.len(), 4);
    let oversized_sh = Shape::new(ElementType::F32, vec![256, 128], None, None)?;
    let oversized_buf =
        sim_client.buffer_from_host(DeviceId(0), oversized_sh, &vec![0_u8; 256 * 128 * 4])?;
    assert!(!oversized_buf.has_inline_small_bytes());

    // Exercise `resolve_device_donation_plan` non-must-alias size mismatch, duplicate target
    // output slot, out-of-range output index, and cross-device buffer skip branches.
    let mut custom_don = sim_client.compile_and_load(
        "mlir",
        br"module @cdon_edges { func.func @main(%x: tensor<4xf32>, %y: tensor<4xf32>) -> tensor<4xf32> { return %x : tensor<4xf32> } }",
        b"",
    )?;
    custom_don.executable.program.buffer_donations = vec![
        crate::types::BufferDonationPair::new(
            crate::types::ParameterSlotIndex(0),
            crate::types::OutputSlotIndex(99),
            false,
        ),
        crate::types::BufferDonationPair::new(
            crate::types::ParameterSlotIndex(0),
            crate::types::OutputSlotIndex(0),
            false,
        ),
        crate::types::BufferDonationPair::new(
            crate::types::ParameterSlotIndex(1),
            crate::types::OutputSlotIndex(0),
            false,
        ),
    ];
    let sh_f32_512 = Shape::new(ElementType::F32, vec![512], None, None)?;
    let sh_f32_4_edge = Shape::new(ElementType::F32, vec![4], None, None)?;
    let big_buf = sim_client.buffer_from_host(DeviceId(0), sh_f32_512, &[0_u8; 2048])?;
    let cross_dev_buf =
        sim_client.buffer_from_host(DeviceId(1), sh_f32_4_edge.clone(), &[1_u8; 16])?;
    assert!(
        custom_don
            .execute_on_device_with_options(
                DeviceId(0),
                MemorySpaceId(0),
                &[&big_buf, &cross_dev_buf],
                &[],
            )
            .is_err()
    );
    let shared_buf =
        sim_client.buffer_from_host(DeviceId(0), sh_f32_4_edge.clone(), &[2_u8; 16])?;
    let _ = shared_buf.inc_external_ref();
    let edge_outs_1 = custom_don.execute_on_device_with_options(
        DeviceId(0),
        MemorySpaceId(0),
        &[&shared_buf, &cross_dev_buf],
        &[],
    )?;
    assert_eq!(edge_outs_1.len(), 1);
    assert!(!shared_buf.is_deleted());
    assert!(!cross_dev_buf.is_deleted());
    let _ = shared_buf.dec_external_ref();

    let ok_don_0 = sim_client.buffer_from_host(DeviceId(0), sh_f32_4_edge.clone(), &[3_u8; 16])?;
    let dup_don_1 = sim_client.buffer_from_host(DeviceId(0), sh_f32_4_edge, &[4_u8; 16])?;
    let edge_outs_2 = custom_don.execute_on_device_with_options(
        DeviceId(0),
        MemorySpaceId(0),
        &[&ok_don_0, &dup_don_1],
        &[],
    )?;
    assert_eq!(edge_outs_2.len(), 1);
    assert!(ok_don_0.is_deleted());
    assert!(!dup_don_1.is_deleted());

    // Exercise all `read_into_host_slice` branches (`is_deleted`, `copy_len == 0`, inline cache hit,
    // uncached `copy_len < sz`, and uncached `copy_len == sz`):
    assert!(ok_don_0.read_into_host_slice(&mut [0_u8; 4]).is_err());
    assert_eq!(dup_don_1.read_into_host_slice(&mut [])?, 0);
    let mut cached_part = [0_u8; 4];
    assert_eq!(dup_don_1.read_into_host_slice(&mut cached_part)?, 4);
    for _ in 0..16_usize {
        *dup_don_1.inline_small_bytes.lock() = None;
        let mut partial = [0_u8; 8];
        assert_eq!(dup_don_1.read_into_host_slice(&mut partial)?, 8);
        *dup_don_1.inline_small_bytes.lock() = None;
        let mut full = [0_u8; 16];
        assert_eq!(dup_don_1.read_into_host_slice(&mut full)?, 16);
    }
    // Exercise `shard_input_cache` warm hit and donated-input bypass on 4-device collective SPMD execution:
    let spmd_don_mlir = b"module @spmd_don {\n\
      func.func public @main(%a: tensor<8xf32> {tf.aliasing_output = 0 : i32}, %b: tensor<8xf32>) -> tensor<8xf32> {\n\
        %0 = stablehlo.add %a, %b : tensor<8xf32>\n\
        %1 = \"stablehlo.all_reduce\"(%0) ({ ^bb0(%x: tensor<f32>, %y: tensor<f32>): %s = stablehlo.add %x, %y : tensor<f32> stablehlo.return %s : tensor<f32> }) : (tensor<8xf32>) -> tensor<8xf32>\n\
        return %1 : tensor<8xf32>\n\
      }\n\
    }";
    let spmd_don_exec = sim_client.compile_and_load("mlir", spmd_don_mlir, b"")?;
    let sb_w0 = sim_client.buffer_from_host(DeviceId(0), sh_f32_8.clone(), &[1_u8; 32])?;
    let sb_w1 = sim_client.buffer_from_host(DeviceId(1), sh_f32_8.clone(), &[1_u8; 32])?;
    let sb_w2 = sim_client.buffer_from_host(DeviceId(2), sh_f32_8.clone(), &[1_u8; 32])?;
    let sb_w3 = sim_client.buffer_from_host(DeviceId(3), sh_f32_8.clone(), &[1_u8; 32])?;
    for _ in 0..2_usize {
        let sa0 = sim_client.buffer_from_host(DeviceId(0), sh_f32_8.clone(), &[2_u8; 32])?;
        let sa1 = sim_client.buffer_from_host(DeviceId(1), sh_f32_8.clone(), &[2_u8; 32])?;
        let sa2 = sim_client.buffer_from_host(DeviceId(2), sh_f32_8.clone(), &[2_u8; 32])?;
        let sa3 = sim_client.buffer_from_host(DeviceId(3), sh_f32_8.clone(), &[2_u8; 32])?;
        let spmd_outs = spmd_don_exec.execute_all_devices_with_options(
            MemorySpaceId(0),
            &[
                &[&sa0, &sb_w0],
                &[&sa1, &sb_w1],
                &[&sa2, &sb_w2],
                &[&sa3, &sb_w3],
            ],
            &[],
        )?;
        assert_eq!(spmd_outs.len(), 4);
    }
    spmd_don_exec.delete();

    // Cover zero-copy `PjrtCoreBuffer::bitcast` (`>= 4096` B, `storage_refcount > 1`) delete & donation checks
    let sh_f32_1024 = Shape::new(ElementType::F32, vec![1024], None, None)?;
    let base_bc = sim_client.buffer_from_host(DeviceId(0), sh_f32_1024.clone(), &[7_u8; 4096])?;
    let non_eq_bc = base_bc.bitcast(ElementType::F32, vec![2048])?;
    assert_ne!(non_eq_bc.address, base_bc.address);
    non_eq_bc.delete()?;
    let small_bc = sim_client
        .buffer_from_host(DeviceId(0), sh_f32_8.clone(), &[1_u8; 32])?
        .bitcast(ElementType::S32, vec![8])?;
    small_bc.delete()?;
    let view_bc = base_bc.bitcast(ElementType::S32, vec![32, 32])?;
    assert_eq!(view_bc.address, base_bc.address);
    assert!(!base_bc.validate_for_donation(
        "opt_alias",
        0,
        0,
        sh_f32_1024.on_device_byte_size(),
        false
    )?);
    assert!(
        base_bc
            .validate_for_donation("must_alias", 0, 0, sh_f32_1024.on_device_byte_size(), true)
            .is_err()
    );
    view_bc.delete()?;
    assert_eq!(base_bc.to_host_bytes()?, vec![7_u8; 4096]);
    assert!(base_bc.validate_for_donation(
        "sole_owner",
        0,
        0,
        sh_f32_1024.on_device_byte_size(),
        true
    )?);
    base_bc.delete()?;

    // Cover `spmd_shard_states` error restoration (`deleted` buffer + `to_host_bytes` HAL error)
    // and `SPMDFullToShardShape` `src_slot < output_slot`, `src_slot > output_slot`, `src_slot == output_slot`
    let mut f2s_prog = CompiledProgram::compile(
        "mlir",
        br"module @f2s_slots {
          func.func @main(%a: tensor<8xf32>) -> tensor<8xf32> {
            %0 = stablehlo.add %a, %a : tensor<8xf32>
            return %0 : tensor<8xf32>
          }
        }",
        b"",
    )?;
    let mk_f2s = |src: usize, dst: usize| crate::compiler::TpuInstructionBundle {
        pc_offset: 0,
        opcode: crate::compiler::TpuOpCode::Identity,
        operand_slots: vec![src],
        output_slot: dst,
        sync_flag_id: 1,
        attrs: crate::compiler::InstructionAttrs {
            custom_call_target: String::from("SPMDFullToShardShape"),
            output_shape: Some(sh_f32_8.clone()),
            ..crate::compiler::InstructionAttrs::default()
        },
    };
    let add_tmp = crate::compiler::TpuInstructionBundle {
        pc_offset: 0,
        opcode: crate::compiler::TpuOpCode::AddF32,
        operand_slots: vec![0, 0],
        output_slot: 3,
        sync_flag_id: 0,
        attrs: crate::compiler::InstructionAttrs {
            output_shape: Some(sh_f32_8.clone()),
            ..crate::compiler::InstructionAttrs::default()
        },
    };
    f2s_prog.instruction_bundles = vec![
        mk_f2s(0, 2),
        mk_f2s(2, 1),
        mk_f2s(1, 1),
        add_tmp,
        mk_f2s(3, 4),
        mk_f2s(4, 2),
    ];
    f2s_prog.output_slots = Vec::new();
    let f2s_exec = PjrtCoreLoadedExecutable::new(
        PjrtCoreExecutable::new(f2s_prog),
        vec![DeviceId(0), DeviceId(1), DeviceId(2), DeviceId(3)],
        Arc::clone(&sim_client.hal),
    );
    let fb0 = sim_client.buffer_from_host(DeviceId(0), sh_f32_8.clone(), &[3_u8; 32])?;
    let fb1 = sim_client.buffer_from_host(DeviceId(1), sh_f32_8.clone(), &[3_u8; 32])?;
    let fb2 = sim_client.buffer_from_host(DeviceId(2), sh_f32_8.clone(), &[3_u8; 32])?;
    let fb3 = sim_client.buffer_from_host(DeviceId(3), sh_f32_8.clone(), &[3_u8; 32])?;
    let f2s_ok =
        f2s_exec.execute_all_devices(MemorySpaceId(0), &[&[&fb0], &[&fb1], &[&fb2], &[&fb3]])?;
    assert_eq!(f2s_ok.len(), 4);
    let _ = crate::runtime_state::bump_hal_hbm_write_epoch();
    let f2s_warm =
        f2s_exec.execute_all_devices(MemorySpaceId(0), &[&[&fb0], &[&fb1], &[&fb2], &[&fb3]])?;
    assert_eq!(f2s_warm.len(), 4);
    // Exercise `shard_input_cache` hit after `register_buf_ids` swaps (`fb0` <-> `fb1`)
    let _ =
        f2s_exec.execute_all_devices(MemorySpaceId(0), &[&[&fb1], &[&fb0], &[&fb2], &[&fb3]])?;
    let _ =
        f2s_exec.execute_all_devices(MemorySpaceId(0), &[&[&fb0], &[&fb1], &[&fb2], &[&fb3]])?;
    // Exercise 2-device non-fused `is_zero_copy_spmd_alias` warm `register_buf_ids` hit (`continue`):
    let mut alias2_prog = CompiledProgram::compile(
        "mlir",
        br"module @alias2 {
          func.func @main(%a: tensor<8xf32>) -> tensor<8xf32> {
            return %a : tensor<8xf32>
          }
        }",
        b"",
    )?;
    alias2_prog.instruction_bundles = vec![
        crate::compiler::TpuInstructionBundle {
            pc_offset: 0,
            opcode: crate::compiler::TpuOpCode::Identity,
            operand_slots: vec![0],
            output_slot: 2,
            sync_flag_id: 0,
            attrs: crate::compiler::InstructionAttrs {
                custom_call_target: String::from("Sharding"),
                input_shapes: vec![sh_f32_8.clone()],
                output_shape: Some(sh_f32_8.clone()),
                ..crate::compiler::InstructionAttrs::default()
            },
        },
        mk_f2s(2, 1),
    ];
    alias2_prog.output_slots = vec![1];
    let alias2_exec = PjrtCoreLoadedExecutable::new(
        PjrtCoreExecutable::new(alias2_prog),
        vec![DeviceId(0), DeviceId(1)],
        Arc::clone(&sim_client.hal),
    );
    for _ in 0..2_usize {
        let _ = crate::runtime_state::bump_hal_hbm_write_epoch();
        assert_eq!(
            alias2_exec
                .execute_all_devices(MemorySpaceId(0), &[&[&fb0], &[&fb1]])?
                .len(),
            2
        );
    }
    // Exercise `stitched_param_cache` warm hit (`cached_hit == Some`) and non-borrowed (`Sort`) auto-SPMD path
    let mut sort_spmd = sim_client.compile_and_load(
        "mlir",
        br#"module @sort_spmd {
          func.func @main(%x: tensor<8xf32> {mhlo.sharding = "{devices=[4]<=[4]}"}) -> (tensor<8xf32> {mhlo.sharding = "{devices=[4]<=[4]}"}) {
            %0 = "stablehlo.sort"(%x) ({
            ^bb0(%a: tensor<f32>, %b: tensor<f32>):
              %c = stablehlo.compare LT, %a, %b : (tensor<f32>, tensor<f32>) -> tensor<i1>
              stablehlo.return %c : tensor<i1>
            }) {dimension = 0 : i64} : (tensor<8xf32>) -> tensor<8xf32>
            return %0 : tensor<8xf32>
          }
        }"#,
        b"",
    )?;
    sort_spmd.executable.program.num_partitions = 4;
    sort_spmd.pure_small_spmd_eligible = false;
    let ss0 = sim_client.buffer_from_host(DeviceId(0), sh_f32_2.clone(), &[1_u8; 8])?;
    let ss1 = sim_client.buffer_from_host(DeviceId(1), sh_f32_2.clone(), &[2_u8; 8])?;
    let ss2 = sim_client.buffer_from_host(DeviceId(2), sh_f32_2.clone(), &[3_u8; 8])?;
    let ss3 = sim_client.buffer_from_host(DeviceId(3), sh_f32_2, &[4_u8; 8])?;
    for _ in 0..2_usize {
        let sorted_spmd_outs = sort_spmd
            .execute_all_devices(MemorySpaceId(0), &[&[&ss0], &[&ss1], &[&ss2], &[&ss3]])?;
        assert_eq!(sorted_spmd_outs.len(), 4);
    }
    let del_in = sim_client.buffer_from_host(DeviceId(0), sh_f32_8.clone(), &[3_u8; 32])?;
    del_in.delete()?;
    assert!(
        f2s_exec
            .execute_all_devices(MemorySpaceId(0), &[&[&del_in], &[&fb1], &[&fb2], &[&fb3]])
            .is_err()
    );
    let bad_dev_buf = PjrtCoreBuffer::new(
        DeviceId(99),
        MemorySpaceId(0),
        Shape::new(ElementType::F32, vec![128], None, None)?,
        DeviceAddress(0x1000),
        Arc::clone(&sim_client.hal),
    );
    assert!(
        f2s_exec
            .execute_all_devices(
                MemorySpaceId(0),
                &[&[&bad_dev_buf], &[&fb1], &[&fb2], &[&fb3]]
            )
            .is_err()
    );
    assert!(
        global_spmd_device_worker_pool()
            .subteam_threads_for_gang(4)
            .as_usize()
            >= 1
    );

    // Cover 4-device `HardwareAsyncDmaRing` stationary `SPMDFullToShardShape` pre-extraction
    // (`spmd_collective_ring_exec` skip + warm `shard_bid` cache hit in `spmd_shard_stitching`)
    // and `preextract_stationary_spmd_param_shards` edge branches (zero-length alias, in-place alias,
    // `SPMDShardToFullShape` non-expanding, `SPMDFullToShardShape` `None` output_shape, and rank-0 scalar `out_sh`).
    let sh_f32_2_again = Shape::new(ElementType::F32, vec![2], None, None)?;
    let sh_scalar_f32 = Shape::new(ElementType::F32, vec![], None, None)?;
    let mut ring_f2s_prog = CompiledProgram::compile(
        "mlir",
        br"module @ring_f2s {
          func.func @main(%a: tensor<8xf32>) -> tensor<2xf32> {
            %0 = stablehlo.slice %a [0:2] : (tensor<8xf32>) -> tensor<2xf32>
            return %0 : tensor<2xf32>
          }
        }",
        b"",
    )?;
    ring_f2s_prog.opcode = crate::compiler::TpuOpCode::AllReduceSumF32;
    ring_f2s_prog.parameter_shapes = vec![sh_f32_8.clone()];
    ring_f2s_prog.output_shapes = vec![sh_f32_2_again.clone()];
    ring_f2s_prog.output_slots = vec![2];
    ring_f2s_prog.instruction_bundles = vec![
        crate::compiler::TpuInstructionBundle {
            pc_offset: 0,
            opcode: crate::compiler::TpuOpCode::CustomCall,
            operand_slots: vec![0],
            output_slot: 1,
            sync_flag_id: 0,
            attrs: crate::compiler::InstructionAttrs {
                custom_call_target: String::from("SPMDFullToShardShape"),
                output_shape: Some(sh_f32_2_again.clone()),
                ..crate::compiler::InstructionAttrs::default()
            },
        },
        crate::compiler::TpuInstructionBundle {
            pc_offset: 1,
            opcode: crate::compiler::TpuOpCode::AllReduceSumF32,
            operand_slots: vec![1],
            output_slot: 2,
            sync_flag_id: 0,
            attrs: crate::compiler::InstructionAttrs {
                input_shapes: vec![sh_f32_2_again.clone()],
                output_shape: Some(sh_f32_2_again.clone()),
                ..crate::compiler::InstructionAttrs::default()
            },
        },
    ];
    let ring_f2s_exec = PjrtCoreLoadedExecutable::new(
        PjrtCoreExecutable::new(ring_f2s_prog.clone()),
        vec![DeviceId(0), DeviceId(1), DeviceId(2), DeviceId(3)],
        Arc::clone(&sim_client.hal),
    );
    for _ in 0..2_usize {
        let _ = crate::runtime_state::bump_hal_hbm_write_epoch();
        let outs = ring_f2s_exec
            .execute_all_devices(MemorySpaceId(0), &[&[&fb0], &[&fb1], &[&fb2], &[&fb3]])?;
        assert_eq!(outs.len(), 4);
    }

    // Also run with same-size `SPMDFullToShardShape` (`o_len == 32 == src_len`) across 2 epochs
    // so `o_len > 0 && o_len < src_len` hits `o_len > 0` true with `o_len < src_len` false.
    let mut ring_f2s_eq = ring_f2s_prog;
    ring_f2s_eq.output_shapes = vec![sh_f32_8.clone()];
    ring_f2s_eq.instruction_bundles[0].attrs.output_shape = Some(sh_f32_8.clone());
    ring_f2s_eq.instruction_bundles[1].attrs.input_shapes = vec![sh_f32_8.clone()];
    ring_f2s_eq.instruction_bundles[1].attrs.output_shape = Some(sh_f32_8.clone());
    let ring_f2s_eq_exec = PjrtCoreLoadedExecutable::new(
        PjrtCoreExecutable::new(ring_f2s_eq),
        vec![DeviceId(0), DeviceId(1), DeviceId(2), DeviceId(3)],
        Arc::clone(&sim_client.hal),
    );
    for _ in 0..2_usize {
        let _ = crate::runtime_state::bump_hal_hbm_write_epoch();
        assert_eq!(
            ring_f2s_eq_exec
                .execute_all_devices(MemorySpaceId(0), &[&[&fb0], &[&fb1], &[&fb2], &[&fb3]])?
                .len(),
            4
        );
    }

    let mk_shard_state = || {
        parking_lot::Mutex::new(AlignedSpmdDeviceShardState {
            vm: crate::hal::TpuCoreVmState::new(),
            registers: vec![vec![0_u8; 16], Vec::new(), Vec::new(), Vec::new()],
            register_buf_ids: vec![77, 0, 0, 0],
            register_slab_extents: vec![(0, 0); 4],
            last_result: Vec::new(),
        })
    };
    let mut edge_states = vec![
        mk_shard_state(),
        mk_shard_state(),
        mk_shard_state(),
        mk_shard_state(),
    ];
    let edge_bundles = vec![
        // `is_sharding_alias` on empty slot 1 (`first_src_len == 0`)
        crate::compiler::TpuInstructionBundle {
            pc_offset: 0,
            opcode: crate::compiler::TpuOpCode::CustomCall,
            operand_slots: vec![1],
            output_slot: 2,
            sync_flag_id: 0,
            attrs: crate::compiler::InstructionAttrs {
                custom_call_target: String::from("Sharding"),
                output_shape: None,
                ..crate::compiler::InstructionAttrs::default()
            },
        },
        // `is_sharding_alias && stationary_src && b.output_slot == src_s` (`0 -> 0`)
        crate::compiler::TpuInstructionBundle {
            pc_offset: 1,
            opcode: crate::compiler::TpuOpCode::CustomCall,
            operand_slots: vec![0],
            output_slot: 0,
            sync_flag_id: 0,
            attrs: crate::compiler::InstructionAttrs {
                custom_call_target: String::from("Sharding"),
                output_shape: Some(sh_f32_2_again.clone()),
                ..crate::compiler::InstructionAttrs::default()
            },
        },
        // `SPMDShardToFullShape` on empty slot 1 (`first_src_len == 0`) and non-expanding (`out_bytes <= first_src_len`)
        crate::compiler::TpuInstructionBundle {
            pc_offset: 2,
            opcode: crate::compiler::TpuOpCode::CustomCall,
            operand_slots: vec![1],
            output_slot: 2,
            sync_flag_id: 0,
            attrs: crate::compiler::InstructionAttrs {
                custom_call_target: String::from("SPMDShardToFullShape"),
                output_shape: Some(sh_f32_2_again),
                ..crate::compiler::InstructionAttrs::default()
            },
        },
        // `SPMDFullToShardShape` with `output_shape: None`
        crate::compiler::TpuInstructionBundle {
            pc_offset: 3,
            opcode: crate::compiler::TpuOpCode::CustomCall,
            operand_slots: vec![1],
            output_slot: 2,
            sync_flag_id: 0,
            attrs: crate::compiler::InstructionAttrs {
                custom_call_target: String::from("SPMDFullToShardShape"),
                output_shape: None,
                ..crate::compiler::InstructionAttrs::default()
            },
        },
    ];
    assert!(
        PjrtCoreLoadedExecutable::preextract_stationary_spmd_param_shards(
            &edge_bundles,
            4,
            &mut edge_states,
        )
    );

    // Rank-0 scalar `out_sh` (`g.dims.first_mut() == None`) inside stationary `SPMDFullToShardShape`
    let mut scalar_states = vec![
        mk_shard_state(),
        mk_shard_state(),
        mk_shard_state(),
        mk_shard_state(),
    ];
    let scalar_f2s = vec![crate::compiler::TpuInstructionBundle {
        pc_offset: 10,
        opcode: crate::compiler::TpuOpCode::CustomCall,
        operand_slots: vec![0],
        output_slot: 3,
        sync_flag_id: 0,
        attrs: crate::compiler::InstructionAttrs {
            custom_call_target: String::from("SPMDFullToShardShape"),
            output_shape: Some(sh_scalar_f32),
            ..crate::compiler::InstructionAttrs::default()
        },
    }];
    assert!(
        PjrtCoreLoadedExecutable::preextract_stationary_spmd_param_shards(
            &scalar_f2s,
            4,
            &mut scalar_states,
        )
    );
    scalar_states[0].get_mut().registers[3].clear();
    assert!(
        PjrtCoreLoadedExecutable::preextract_stationary_spmd_param_shards(
            &scalar_f2s,
            4,
            &mut scalar_states,
        )
    );
    Ok(())
}
