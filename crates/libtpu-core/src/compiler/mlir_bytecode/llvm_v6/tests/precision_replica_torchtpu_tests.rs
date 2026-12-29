//! Unit tests for precision configs, Mosaic/Pallas/Shardy ops, and `TorchTPU` shapes.
#![allow(clippy::too_many_lines)]

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

/// Exercises `vhlo` (`tag = 11`) and `stablehlo` (`tag = 8`) `Precision` decoding and emission across `dot_general` (`<5`, `5`,
///
/// and `12` props + dict fallback) and `convolution` (`<17` and `17` props).
#[test]
#[allow(clippy::too_many_lines)]
fn test_v6_precision_config_decode_and_emit_dot_and_convolution() {
    let strs = Vec::new();
    for (code, expected) in [(0_u64, "DEFAULT"), (1, "HIGH"), (2, "HIGHEST")] {
        assert!(matches!(
            decode_v6_attr("vhlo", &[uv(11), uv(code)].concat(), &strs),
            Ok(RawV6Attr::Precision(p)) if p == expected
        ));
        assert!(matches!(
            decode_v6_attr("stablehlo", &[uv(8), uv(code)].concat(), &strs),
            Ok(RawV6Attr::Precision(p)) if p == expected
        ));
    }

    let tables = V6Tables {
        attrs: vec![
            RawV6Attr::Precision("DEFAULT"),                        // 0
            RawV6Attr::Precision("HIGH"),                           // 1
            RawV6Attr::Precision("HIGHEST"),                        // 2
            RawV6Attr::Array(vec![1, 1]),                           // 3: [HIGH, HIGH]
            RawV6Attr::Array(vec![2, 2]),                           // 4: [HIGHEST, HIGHEST]
            RawV6Attr::Array(vec![0, 0]),                           // 5: [DEFAULT, DEFAULT]
            RawV6Attr::Array(vec![1, 9]),                           // 6: mixed invalid array
            RawV6Attr::Array(Vec::new()),                           // 7: empty array
            RawV6Attr::DotDims(vec![], vec![], vec![1], vec![0]),   // 8
            RawV6Attr::Int(1),                                      // 9
            RawV6Attr::DenseArray(1, 0_i64.to_le_bytes().to_vec()), // 10
            RawV6Attr::Str(String::from("precision_config")),       // 11
            RawV6Attr::Str(String::from("precision")),              // 12
            RawV6Attr::Dict(vec![(11, 3)]),                         // 13
            RawV6Attr::Dict(vec![(12, 4)]),                         // 14
        ],
        types: vec![RawV6Type::Float("f32"), RawV6Type::Tensor(vec![4, 4], 0)],
        props: vec![
            vec![8, (3 << 1) | 1],   // 0: 2-prop dot_general optional HIGH
            vec![10, 10, 4, 10, 10], // 1: 5-prop vhlo.dot_general_v1 HIGHEST
            vec![9, 9, 10, 9, 10, 9, 9, 3, 10, 9, 10, 9], // 2: 12-prop vhlo.dot_general_v2 HIGH
            vec![8, (5 << 1) | 1],   // 3: 2-prop dot_general DEFAULT
            vec![8],                 // 4: 1-prop dot_general using dict_attr_idx
            vec![9, 9, 9, 9, 10, 9, 9, 10, 10, 9, 9, 10, 10, 3, 10, 9, 10], // 5: 17-prop conv HIGH
            vec![9, 9, 9, 9, 9, (4 << 1) | 1], // 6: <17-prop conv optional HIGHEST
        ],
    };

    assert_eq!(tables.attr_as_precision_vec(1), vec!["HIGH"]);
    assert_eq!(tables.attr_as_precision_vec(3), vec!["HIGH", "HIGH"]);
    assert_eq!(tables.attr_as_precision_vec(6), Vec::<&str>::new());
    assert_eq!(tables.attr_as_precision_vec(7), Vec::<&str>::new());
    assert_eq!(tables.attr_as_precision_vec(9), Vec::<&str>::new());
    assert_eq!(
        tables.extract_precision_config(&[], &[], &[], Some(13)),
        vec!["HIGH", "HIGH"]
    );
    assert_eq!(
        tables.extract_precision_config(&[], &[], &[], Some(14)),
        vec!["HIGHEST", "HIGHEST"]
    );
    assert_eq!(
        tables.extract_precision_config(&[0], &[0], &[99], Some(9)),
        Vec::<&str>::new()
    );
    assert_eq!(
        tables.extract_precision_config(&[(6 << 1) | 1], &[0], &[], None),
        Vec::<&str>::new()
    );

    let ops = vec![
        V6OpNode {
            name: String::from("stablehlo.dot_general"),
            dict_attr_idx: None,
            prop_idx: Some(0),
            result_types: vec![1],
            operands: vec![0, 0],
            regions: Vec::new(),
        },
        V6OpNode {
            name: String::from("stablehlo.dot_general"),
            dict_attr_idx: None,
            prop_idx: Some(1),
            result_types: vec![1],
            operands: vec![0, 0],
            regions: Vec::new(),
        },
        V6OpNode {
            name: String::from("stablehlo.dot_general"),
            dict_attr_idx: None,
            prop_idx: Some(2),
            result_types: vec![1],
            operands: vec![0, 0],
            regions: Vec::new(),
        },
        V6OpNode {
            name: String::from("stablehlo.dot_general"),
            dict_attr_idx: None,
            prop_idx: Some(3),
            result_types: vec![1],
            operands: vec![0, 0],
            regions: Vec::new(),
        },
        V6OpNode {
            name: String::from("stablehlo.dot_general"),
            dict_attr_idx: Some(14),
            prop_idx: Some(4),
            result_types: vec![1],
            operands: vec![0, 0],
            regions: Vec::new(),
        },
        V6OpNode {
            name: String::from("stablehlo.convolution"),
            dict_attr_idx: None,
            prop_idx: Some(5),
            result_types: vec![1],
            operands: vec![0, 0],
            regions: Vec::new(),
        },
        V6OpNode {
            name: String::from("stablehlo.convolution"),
            dict_attr_idx: None,
            prop_idx: Some(6),
            result_types: vec![1],
            operands: vec![0, 0],
            regions: Vec::new(),
        },
    ];
    let mut ssa = vec![String::from("%arg0")];
    let mut tmp = 0_usize;
    let mut out = String::new();
    emit_v6_ops(&ops, &tables, &mut ssa, &mut tmp, 2, &mut out);
    assert!(out.contains("precision = [HIGH, HIGH]"));
    assert!(out.contains("precision = [HIGHEST, HIGHEST]"));
    assert!(
        out.contains("precision_config = [#stablehlo<precision HIGH>, #stablehlo<precision HIGH>]")
    );
    assert!(out.contains(
        "precision_config = [#stablehlo<precision HIGHEST>, #stablehlo<precision HIGHEST>]"
    ));
}

/// Exercises `0.0.54` Mosaic `tpu.region`, `tpu.prng_random_bits`, `mosaic_custom_call`, and `Shardy` dialect classification.
#[test]
#[allow(clippy::too_many_lines)]
fn test_0_0_54_mosaic_pallas_and_shardy_dialect_coverage() {
    use crate::compiler::ast::{AstOpKind, DialectKind};
    use crate::compiler::mlir_bytecode::VhloVersion;
    use crate::compiler::opcode::TpuOpCode;
    use crate::compiler::parser::classify_ast_operation;
    use crate::types::ElementType;

    assert!(VhloVersion::V1_27_1.is_supported());
    assert!(VhloVersion::V1_27_4.is_supported());
    assert!(VhloVersion::V1_27_4 > VhloVersion::V1_27_1);
    let empty_attrs = BTreeMap::new();
    for (dialect, mnem, expected) in [
        (
            DialectKind::TpuMosaic,
            "prng_random_bits",
            AstOpKind::HardwareOp(TpuOpCode::RngBitGenerator),
        ),
        (
            DialectKind::StableHlo,
            "prng_random_bits",
            AstOpKind::HardwareOp(TpuOpCode::RngBitGenerator),
        ),
        (
            DialectKind::TpuMosaic,
            "stochastic_convert",
            AstOpKind::HardwareOp(TpuOpCode::Convert),
        ),
        (
            DialectKind::TpuMosaic,
            "dynamic_gather",
            AstOpKind::HardwareOp(TpuOpCode::Gather),
        ),
        (
            DialectKind::TpuMosaic,
            "iota",
            AstOpKind::HardwareOp(TpuOpCode::Iota),
        ),
        (
            DialectKind::TpuMosaic,
            "pack_elementwise",
            AstOpKind::HardwareOp(TpuOpCode::Reshape),
        ),
        (
            DialectKind::TpuMosaic,
            "core_id",
            AstOpKind::MosaicSemaphore(String::from("core_id")),
        ),
        (
            DialectKind::Sdy,
            "all_gather",
            AstOpKind::HardwareOp(TpuOpCode::AllGather),
        ),
        (
            DialectKind::Sdy,
            "all_reduce",
            AstOpKind::HardwareOp(TpuOpCode::AllReduceSumF32),
        ),
        (
            DialectKind::Sdy,
            "reduce_scatter",
            AstOpKind::HardwareOp(TpuOpCode::ReduceScatter),
        ),
        (
            DialectKind::Sdy,
            "all_to_all",
            AstOpKind::HardwareOp(TpuOpCode::AllToAll),
        ),
    ] {
        assert_eq!(
            classify_ast_operation(dialect, mnem, ElementType::Bf16, &empty_attrs, &[]),
            expected
        );
    }

    let tables = V6Tables {
        types: vec![RawV6Type::Float("bf16"), RawV6Type::Tensor(vec![8, 128], 0)],
        attrs: vec![
            RawV6Attr::Str(String::from("mosaic_custom_call")),
            RawV6Attr::Str(String::from("{}")),
        ],
        props: vec![vec![1, 0]],
    };
    let region_mop = V6OpNode {
        name: String::from("tpu.region"),
        dict_attr_idx: None,
        prop_idx: None,
        result_types: Vec::new(),
        operands: Vec::new(),
        regions: vec![V6Region {
            is_isolated: false,
            arg_types: Vec::new(),
            ops: vec![
                V6OpNode {
                    name: String::from("tpu.strided_load"),
                    dict_attr_idx: None,
                    prop_idx: None,
                    result_types: vec![1],
                    operands: vec![0],
                    regions: Vec::new(),
                },
                V6OpNode {
                    name: String::from("tpu.matmul"),
                    dict_attr_idx: None,
                    prop_idx: None,
                    result_types: vec![1],
                    operands: vec![1, 1],
                    regions: Vec::new(),
                },
                V6OpNode {
                    name: String::from("tpu.strided_store"),
                    dict_attr_idx: None,
                    prop_idx: None,
                    result_types: Vec::new(),
                    operands: vec![2],
                    regions: Vec::new(),
                },
            ],
        }],
    };
    let mut m_ssa = vec![String::from("%arg0")];
    let mut stored_out = None;
    let mut tmp = 0_usize;
    let mut out = String::new();
    emit_mosaic_kernel_op(
        &region_mop,
        &tables,
        &mut m_ssa,
        &mut stored_out,
        "tensor<8x128xbf16>",
        "  ",
        &mut tmp,
        &mut out,
    );
    assert!(out.contains("stablehlo.dot_general"));
    assert_eq!(stored_out.as_deref(), Some("%mk0"));

    let cc_op = V6OpNode {
        name: String::from("stablehlo.custom_call"),
        dict_attr_idx: None,
        prop_idx: Some(0),
        result_types: vec![1],
        operands: vec![0],
        regions: Vec::new(),
    };
    let mut cc_ssa = vec![String::from("%arg0")];
    let mut cc_out = String::new();
    emit_v6_ops(&[cc_op], &tables, &mut cc_ssa, &mut tmp, 2, &mut cc_out);
    assert!(cc_out.contains("mosaic_custom_call"));
}

/// Exercises `JAX 0.12.1` `ReplicaGroupMeshAxesV1Attr` (`tag = 23`), `AxisRefV1Attr` (`tag = 22`), 2D `DenseIntElementsV1Attr` `replica_groups`,
///
/// `vhlo.broadcast_v1` leading-axis expansion, and `TorchTPU 0.3.0` zero-extent `tensor<0xbf16>` shape preservation.
#[test]
#[allow(clippy::too_many_lines)]
fn test_0_0_54_jax_replica_group_mesh_axes_and_torchtpu_zero_extent_shapes() {
    use crate::compiler::CompiledProgram;
    use crate::compiler::ast::{
        DenseElementsAttr, DimensionSize, MlirAttribute, RankedTensorType, SdyMeshAttr,
        expand_mesh_axes_to_replica_groups, parse_replica_group_mesh_axes_text,
    };
    use crate::compiler::opcode::TpuOpCode;
    use crate::types::ElementType;

    // 1. Real JAX 0.12.1 `shard_map` VHLO portable bytecode (`all_gather_v2` + `all_reduce_v2`)
    let jax_shard_map_b64 = "TUzvUg1TdGFibGVITE9fdjEuMjUuMwABLQcBBQkXAQUPEwMHFxsfBQ0jJysvMzcD67sZAXkHCw8LDw8TCwsLCwsPDw8PCw8bCw8LDwsLEwsTGw8bDwsLDxsLCw8LDw8LGwsbCwsPCw8LDxsbCw8PCw8DExcPDw8bFw8TEwUxDwsLDwsLDxMLCwsLDw8PDwtPLy8PDw8LAQsPDxcHFwUPFwcXBxMPFwJ+BR8FHR1DRQUfHSELHQdtAwMxMwUhBSMFJQUnBQsdSQEdWVsdXRsdX2EFKR1vcQMFJykrLQUrEQERBS0RAQUFLwUxAwM1NwUzAQU5PQMFDxETOxEDEQMFDxUTPxEDBQU1BTcdB0ctAwcRGX0FOQkXHU9RBTsVUxsdVVcFPS0DBxUX6wU/LQMHFzmHBUEFQx1jAQVFHWdpBUcdB2stAwcTOVctAwcTH2sFSR0hAR11dwVLFQsLBQV9fwEPA4EDIxEDJwUNSwWDhwELA4UBAQkjAQsBAQEBBREVExEFHTUFAwMDkw0BIxcDA5kNA5udHU0dTx1RHVMTEQEvjacDA6ktqwEdIx8TIQIAAAAAAAAABAAAAAAAAAAfExEAAAAAAAAAAB8TEQEAAAAAAAAAL421AwO3LbkBHScBAgIBAgQbBSERBwsbBQkRBykFIRENCSkFCRENHSkDCREpAQ0RAwsDCwQ6AgUDUQElAQcEEgIDAQ0FQQENAwVBBQ0FDVABBwcE4QMJEwMXGQABBhkDBQMBB1ZNCQMFAwMHBJcDDRsDEx8AAQYFAw8DAQ9GBQsDCwMDEUZlDQMPAwUTVgkPAw8DBwcELQMHCwUrIysjABUGcwMVBQEDCwQJAwUBBgkDCQMJCQQfAwsBBh0DCwMFCwQdAwcGAwEFAQDKBlUPCw8hCQ0NFRcREwclBRcPCx8PJSkLDQsLCyMTDx0THREVDycLDzcLCRFidWlsdGluAHNkeQB2aGxvAHVucmVhbGl6ZWRfY29udmVyc2lvbl9jYXN0AG1vZHVsZQBtZXNoAG1hbnVhbF9jb21wdXRhdGlvbgByZXR1cm4AcmV0dXJuX3YxAGZ1bmNfdjEAYWxsX2dhdGhlcl92MgBzbGljZV92MQBhbGxfcmVkdWNlX3YyAGFkZF92MQA8c3RyaW5nPgBmbi48bG9jYWxzPi5ib2R5AG5hbWUAZGF0YQBzaXplAG1vZGVsAHBzdW0AbWhsby5udW1fcGFydGl0aW9ucwBtaGxvLm51bV9yZXBsaWNhcwBqaXRfZm4Ac3RhYmxlaGxvLm1lc2gAYXhlcwBtZXNoXzAAYWxsX2dhdGhlcgB4AGppdChmbikvc2hhcmRfbWFwAGZuADxtb2R1bGU+AGppdChmbikAc2hhcmRfbWFwOgBzaGFyZF9tYXAAc2xpY2UAcHN1bToAYWRkAGpheC5yZXN1bHRfaW5mbwByZXN1bHQAbWFpbgBwdWJsaWMACEMRBV8BBXkXBXlBC5GVl5+hB3uJewmji6WPB62vsQeLs48=";
    let jax_bytes = decode_base64_bytes(jax_shard_map_b64).unwrap_or_default();
    assert_ne!(jax_bytes.len(), 0);
    let jax_prog_res = CompiledProgram::compile("mlir", &jax_bytes, b"");
    assert!(jax_prog_res.is_ok());
    if let Ok(jax_prog) = jax_prog_res {
        let ag = jax_prog
            .instruction_bundles
            .iter()
            .find(|b| b.opcode == TpuOpCode::AllGather);
        let ar = jax_prog
            .instruction_bundles
            .iter()
            .find(|b| b.opcode == TpuOpCode::AllReduceSumF32);
        assert!(ag.is_some_and(|b| b.attrs.replica_groups == vec![vec![0, 1, 2, 3]]));
        assert!(
            ar.is_some_and(|b| b.attrs.replica_groups == vec![vec![0], vec![1], vec![2], vec![3]])
        );
    }

    // 2. Real TorchTPU 0.3.0 zero-extent `prog_029.mlir` (`tensor<0xbf16>` constant return)
    let torch_zero_b64 = "TUzvUg1TdGFibGVITE9fdjEuMjQuMAABGQUBBQkBAwsDBw8TFwMpEwcBCQcLDwsDCwsLCwsXAwcTEwcCPR8FDR0HAQUPAwEjAx0RHRMfAQUAACkDAQURAQMBBQRBBQFQAQEHBDEDAQUDUAEDBwQdAwMJBUIFBQMBBwQBAwEGAwEFAQAiAxUDC3+NFRkRDwsRYnVpbHRpbgB2aGxvAG1vZHVsZQBmdW5jX3YxAGNvbnN0YW50X3YxAHJldHVybl92MQB0dF9qaXRfc2NhbGVkX2RvdF9wcm9kdWN0X2Z1c2VkX2F0dGVudGlvbl9vdmVycmlkZWFibGVfYmFja3dhcmRfemVyb3MAc2NhbGVkX2RvdF9wcm9kdWN0X2Z1c2VkX2F0dGVudGlvbl9vdmVycmlkZWFibGVfYmFja3dhcmQvemVyb3MAbWFpbgAACBkHBQcBCwkLCQ0PAxE=";
    let torch_bytes = decode_base64_bytes(torch_zero_b64).unwrap_or_default();
    let torch_prog_res = CompiledProgram::compile("mlir", &torch_bytes, b"");
    assert!(torch_prog_res.is_ok());
    if let Ok(torch_prog) = torch_prog_res {
        assert_eq!(
            torch_prog.output_shapes.first().map(|s| s.dims.as_slice()),
            Some(&[0_i64][..])
        );
    }

    let vhlo107_b64 = "TUzvUg1TdGFibGVITE9fdjEuOS4wAAE5BwEFCSMBAw8DAxMFHxcbHyMnKy8zNzs/Q0dLTwNaAucvAXMLCxMjEwsLCw8LDwsTEwsTCw8bCwsLDwsTExMXFxcTExMTExMTExMTExMTExMTExMTExMXExMTExMDBRMPBXELCw8LCwsLCwsLLxMLLwsLCxcLGxMLCxsTCwsLDxMLCwsLCwsLD48fFwsbCwsLEwsLGwsLCy8vLwEFDw8FKx8HHx8HDwcfHxMfHxcTHxcfBxMfFwKuCAUpBSsXAQsVAwcDCQ8RExUDAwsNBS0FLwUxEQERBTMRAQUFNRcBAwMDAx0fBTcDAyEjBTkBAyUDBScpKy0FOwU9BT8RAxEFCRcBBQcXAQkHFwEpBxcBC+4CFwELXgMXAQvSAxcBDRkXAQ8ZFwERGRcBExkXARUZFwEfDxcBFxkXARdBFwEZHRcBGxMXASk3FwErGRcBLRUXAS8VFwExFRcBMxUXATUVFwE3FRcBOQsXAQk1FwEJbRcBCSICAwMDywMDA9MDAwPZFwEjFRcBJQsFA3UBAz0RIycDAR8pAR1BBQMdKx1DHUUdRx1JHx8RAQAAAAAAAAADBY+PFwEfHxEAAAAAAAAAAB1LHU0LAwMHm52lDQENBYGfhaMNA4OhHU8dUQ0FgaeFqw0Dg6kdUx1VIyEDA7ENA7O1HVcdWR1bHV0jIx1fIyUTDQUfLUEAAAAAAAAAAAEAAAAAAAAAAgAAAAAAAAADAAAAAAAAAB8PCQAAgD8pAQEByScBDQXNz5OVHWEdYx1lDQPV1x1nHWkNBZOV290dax1tHW8fFxEIAAAAAAAAAB8XEQAAAAAAAAAAHxcRAQAAAAAAAAABAgIBAgQpBQICAggRBSkFAgICEAcpBQICAhARHSkBEQkpBQIQAggHKQUCCAIQBykDCQ0pBQIQAiAHKQUCIAIQBykFISERKQMFDREHCRkbAx0RAwUDBREHCRMVAwtDKQMBDSkFAgICCAcpBQURDQTOAwUBURkHAQcEpgMDAREDQTEbAwdQMwUHBHMDExcHE2MzZTdnAA9HBWkHBwkTFQcBAwULRwVrCQMLBwcJCw9HBW0LAwsDDSFGbw0DHQMPBQRxAxEHUDUPBwSDAxEjAwtRABVCUxEDDxdGVRMDBQMDGQZXAwUDARtGWRUDBQMHDQZbAwUFBQkdBl0DBQUFCx8GXwMFBQENBQRhAw8HUAUXBwSlAxEbBxM3JzkrOwAJRj0ZAwUFAQMLRj8bAwUDBxEGQQMrAwkJRkMZAwsFCwUTVkUdAwsDDQcELQMHCwUfSR9LAA0GTQMPBQEDBQRPAwUFBEcDDwYDAQUBAKYOcTdbLRMXN7crEQ8LDyErRytHMSlBCx0jAwsHCwsfGSUpOx8zBRMZFR8VKRkdFx8PER8RFQsPCwkRYnVpbHRpbgBzZHkAdmhsbwBtb2R1bGUAbWVzaAByZXR1cm5fdjEAZnVuY192MQBkb3RfZ2VuZXJhbF92MgBjYWxsX3YxAGFkZF92MQBjdXN0b21fY2FsbF92MQBjb252ZXJ0X3YxAGFsbF9yZWR1Y2VfdjIAY29uc3RhbnRfdjEAYnJvYWRjYXN0X2luX2RpbV92MQBuZWdhdGVfdjEAZXhwb25lbnRpYWxfdjIAZGl2aWRlX3YxAG11bHRpcGx5X3YxAHNsaWNlX3YxAC0AbWhsby5mcm9udGVuZF9hdHRyaWJ1dGVzAHhsYS5zZHkubWVzaGVzAHttZXNoID0gI3NkeS5tZXNoPFsidHAiPTRdPn0AbWhsby5udW1fcGFydGl0aW9ucwBtaGxvLm51bV9yZXBsaWNhcwBqaXRfX2xhbWJkYQBzdGFibGVobG8ubWVzaABheGVzAG5hbWUAdHAAc2l6ZQAAeGxhLnNkeS5zaGFyZGluZwBtaGxvLnNoYXJkaW5nAHNpbHUAeGxhLnNkeS5tYW51YWxfY29tcHV0YXRpb25fYm9keQB4bGEuc2R5Lm1hbnVhbF9heGVzACNzZHk8bWFudWFsX2F4ZXN7InRwIn0+ACNzZHkuc2hhcmRpbmc8QG1lc2gsIFt7fSwgeyJ0cCJ9XT4Ae2RldmljZXM9WzEsNF08PVs0XX0AI3NkeS5zaGFyZGluZzxAbWVzaCwgW3sidHAifSwge31dPgB7ZGV2aWNlcz1bNCwxXTw9WzRdfQBqYXgucmVzdWx0X2luZm8AcmVzdWx0AG1haW4AcHVibGljAHByaXZhdGUAeGxhLnNkeS5pbl9zaGFyZGluZ3MAI3NkeS5zaGFyZGluZ19wZXJfdmFsdWU8WzxAbWVzaCwgW3t9LCB7fV0+LCA8QG1lc2gsIFt7fSwgeyJ0cCJ9XT4sIDxAbWVzaCwgW3sidHAifSwge31dPl0+AHhsYS5zZHkuR2xvYmFsVG9Mb2NhbFNoYXBlAGlubGluZWFibGUAeGxhX2xhdGUAeGxhLnNkeS5vdXRfc2hhcmRpbmdzACNzZHkuc2hhcmRpbmdfcGVyX3ZhbHVlPFs8QG1lc2gsIFt7fSwge31dPl0+AHhsYS5zZHkuTG9jYWxUb0dsb2JhbFNoYXBlAAiVHwUvAQVzLwuZra+3uRGXfdF5f3l5eQOJEZd933l/eXl5B+Hj5Qt5u3mHvQPFA3sDxwt5v3mJfRl3d3t3i3d3jXt3kXcDhwfBw38=";
    let vhlo107_raw = decode_base64_bytes(vhlo107_b64).unwrap_or_default();
    let p_107_res = CompiledProgram::compile("mlir", &vhlo107_raw, b"");
    assert!(p_107_res.is_ok());
    if let Ok(p_107) = p_107_res {
        let ar_107 = p_107
            .instruction_bundles
            .iter()
            .find(|b| b.opcode == TpuOpCode::AllReduceSumF32);
        assert_eq!(
            ar_107
                .and_then(|b| b.attrs.output_shape.as_ref())
                .map(|s| s.dims.as_slice()),
            Some(&[8_i64, 8_i64][..])
        );
    }

    // 3. Textual `#stablehlo.replica_group_mesh_axes`, `broadcast`, and AST helper branches
    assert_eq!(DimensionSize::Static(0).concrete_extent(), 0);
    assert_eq!(DimensionSize::Bounded(0).concrete_extent(), 0);
    assert_eq!(DimensionSize::Static(-1).concrete_extent(), 1);
    assert_eq!(DimensionSize::Dynamic.concrete_extent(), 1);

    let empty_groups: Vec<Vec<usize>> = Vec::new();
    let empty_mesh = SdyMeshAttr::default();
    assert_eq!(
        expand_mesh_axes_to_replica_groups(&empty_mesh, &[]),
        empty_groups
    );
    let dev_only_mesh = SdyMeshAttr {
        name: String::from("m"),
        axes: Vec::new(),
        device_ids: vec![3, 2, 1, 0],
    };
    assert_eq!(
        expand_mesh_axes_to_replica_groups(&dev_only_mesh, &[]),
        vec![vec![3, 2, 1, 0]]
    );
    let mesh_2x2 = SdyMeshAttr {
        name: String::from("m2"),
        axes: vec![(String::from("x"), 2), (String::from("y"), 2)],
        device_ids: vec![0, 1, 2, 3],
    };
    assert_eq!(
        expand_mesh_axes_to_replica_groups(&mesh_2x2, &[String::from("missing")]),
        empty_groups
    );
    assert_eq!(
        expand_mesh_axes_to_replica_groups(&mesh_2x2, &[String::from("x"), String::from("x")]),
        vec![vec![0, 2], vec![1, 3]]
    );
    assert!(parse_replica_group_mesh_axes_text("plain").is_none());
    assert!(parse_replica_group_mesh_axes_text("replica_group_mesh_axes<no_at>").is_none());
    assert!(parse_replica_group_mesh_axes_text("replica_group_mesh_axes<mesh = @>").is_none());
    assert!(
        parse_replica_group_mesh_axes_text("replica_group_mesh_axes<mesh = @m2, axes = [\"x>")
            .is_some()
    );

    let mut meshes = BTreeMap::new();
    assert_eq!(
        MlirAttribute::String(String::from(
            "#stablehlo.replica_group_mesh_axes<mesh = @m2, axes = [\"y\"]>"
        ))
        .to_replica_groups(&meshes),
        empty_groups
    );
    meshes.insert(String::from("m2"), mesh_2x2);
    assert_eq!(
        MlirAttribute::String(String::from("plain")).to_replica_groups(&meshes),
        empty_groups
    );
    assert_eq!(
        MlirAttribute::Bool(true).to_replica_groups(&meshes),
        empty_groups
    );
    assert_eq!(
        MlirAttribute::DenseI64Array(Vec::new()).to_replica_groups(&meshes),
        empty_groups
    );
    assert_eq!(
        MlirAttribute::DenseI64Array(vec![0, 1]).to_replica_groups(&meshes),
        vec![vec![0, 1]]
    );
    let de_empty = MlirAttribute::DenseElements(DenseElementsAttr {
        values_f64: Vec::new(),
        raw_bytes: None,
        is_splat: false,
        tensor_type: None,
    });
    assert_eq!(de_empty.to_replica_groups(&meshes), empty_groups);
    let de_raw = MlirAttribute::DenseElements(DenseElementsAttr {
        values_f64: Vec::new(),
        raw_bytes: Some(
            [0_i64, 1_i64]
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect(),
        ),
        is_splat: false,
        tensor_type: Some(RankedTensorType {
            dims: vec![DimensionSize::Static(2)],
            element_type: ElementType::S64,
            encoding: None,
            layout: None,
        }),
    });
    assert_eq!(de_raw.to_replica_groups(&meshes), vec![vec![0, 1]]);

    let textual_mlir = r#"
module @mesh_axes_and_bcast {
  sdy.mesh @mesh_0 = <["data"=2, "model"=2]>
  func.func @main(%arg0: tensor<4xf32>) -> tensor<2x4xf32> {
%0 = "stablehlo.all_reduce"(%arg0) ({
^bb0(%lhs: tensor<f32>, %rhs: tensor<f32>):
  %sum = stablehlo.add %lhs, %rhs : tensor<f32>
  stablehlo.return %sum : tensor<f32>
}) {replica_groups = #stablehlo.replica_group_mesh_axes<mesh = @mesh_0, axes = [#stablehlo.axis_ref<name = "model">]>} : (tensor<4xf32>) -> tensor<4xf32>
%1 = "stablehlo.broadcast"(%0) {broadcast_sizes = array<i64: 2>} : (tensor<4xf32>) -> tensor<2x4xf32>
return %1 : tensor<2x4xf32>
  }
}
"#;
    let parsed_txt = CompiledProgram::compile("mlir", textual_mlir.as_bytes(), b"");
    assert!(parsed_txt.is_ok());
    if let Ok(tp) = parsed_txt {
        let bcast = tp
            .instruction_bundles
            .iter()
            .find(|b| b.opcode == TpuOpCode::BroadcastInDim);
        assert!(bcast.is_some_and(|b| b.attrs.broadcast_dims == vec![1]));
    }

    // 4. Direct V6Tables branches for 2D DenseElements replica_groups, fallback mesh, SdyAxisRef, broadcast, reduce_scatter, all_to_all
    let mut dense_rg_bytes = Vec::new();
    for v in [0_i64, 1, 2, 3] {
        dense_rg_bytes.extend_from_slice(&v.to_le_bytes());
    }
    let rg_tables = V6Tables {
        types: vec![
            RawV6Type::Float("f32"),
            RawV6Type::Int(64, 0),
            RawV6Type::Tensor(vec![4], 0),
            RawV6Type::Tensor(vec![2, 4], 0),
            RawV6Type::Tensor(vec![2, 2], 1),
        ],
        attrs: vec![
            RawV6Attr::SdyMeshAxis(String::from("x"), 2), // 0
            RawV6Attr::SdyMeshAxis(String::from("y"), 2), // 1
            RawV6Attr::SdyMesh(vec![0, 1]),               // 2
            RawV6Attr::Str(String::from("other_mesh")),   // 3
            RawV6Attr::SdyAxisRef(String::from("y")),     // 4
            RawV6Attr::Array(vec![4]),                    // 5
            RawV6Attr::ReplicaGroupMeshAxes {
                mesh_attr_idx: 99,
                axes_attr_idx: 5,
            }, // 6: fallback unnamed mesh + SdyAxisRef
            RawV6Attr::DenseElements(4, dense_rg_bytes),  // 7: 2x2 i64 replica_groups
            RawV6Attr::Str(String::from("replica_groups")), // 8
            RawV6Attr::Dict(vec![(8, 7)]),                // 9
            RawV6Attr::Int(0),                            // 10
            RawV6Attr::DenseArray(1, 2_i64.to_le_bytes().to_vec()), // 11: broadcast_sizes = [2]
        ],
        props: vec![
            vec![2],                    // 0: unnamed sdy.mesh fallback
            vec![10, (6 << 1) | 1, 10], // 1: reduce_scatter with shifted ReplicaGroupMeshAxes
            vec![10, 10, 10, 10, 10],   // 2: all_to_all using dict_attr_idx 9
            vec![11],                   // 3: stablehlo.broadcast
        ],
    };
    let reduce_reg = V6Region {
        is_isolated: false,
        arg_types: vec![0, 0],
        ops: vec![V6OpNode {
            name: String::from("stablehlo.return"),
            dict_attr_idx: None,
            prop_idx: None,
            result_types: Vec::new(),
            operands: vec![1],
            regions: Vec::new(),
        }],
    };
    let extra_ops = vec![
        V6OpNode {
            name: String::from("stablehlo.reduce_scatter"),
            dict_attr_idx: None,
            prop_idx: Some(1),
            result_types: vec![2],
            operands: vec![0],
            regions: vec![reduce_reg],
        },
        V6OpNode {
            name: String::from("stablehlo.all_to_all"),
            dict_attr_idx: Some(9),
            prop_idx: Some(2),
            result_types: vec![2],
            operands: vec![0],
            regions: Vec::new(),
        },
        V6OpNode {
            name: String::from("stablehlo.broadcast"),
            dict_attr_idx: None,
            prop_idx: Some(3),
            result_types: vec![3],
            operands: vec![0],
            regions: Vec::new(),
        },
    ];
    let mut ssa_extra = vec![String::from("%arg0")];
    let mut tmp_extra = 0_usize;
    let mut out_extra = String::new();
    emit_v6_ops(
        &extra_ops,
        &rg_tables,
        &mut ssa_extra,
        &mut tmp_extra,
        2,
        &mut out_extra,
    );
    assert!(out_extra.contains("replica_groups = dense<[[0, 1], [2, 3]]> : tensor<2x2xi64>"));
    assert!(
        out_extra.contains("stablehlo.broadcast_in_dim %arg0, dims = [1] : () -> tensor<2x4xf32>")
    );

    // 5. Multi-result `sdy.manual_computation` (VJP returning distinct shard + weight-gradient types)
    let mc_reg = V6Region {
        is_isolated: true,
        arg_types: vec![2, 3],
        ops: vec![
            V6OpNode {
                name: String::from("builtin.unrealized_conversion_cast"),
                dict_attr_idx: None,
                prop_idx: None,
                result_types: vec![2],
                operands: vec![0],
                regions: Vec::new(),
            },
            V6OpNode {
                name: String::from("sdy.return"),
                dict_attr_idx: None,
                prop_idx: None,
                result_types: Vec::new(),
                operands: vec![2, 1],
                regions: Vec::new(),
            },
        ],
    };
    let mc_multi_op = V6OpNode {
        name: String::from("sdy.manual_computation"),
        dict_attr_idx: None,
        prop_idx: None,
        result_types: vec![2, 3],
        operands: vec![0, 1],
        regions: vec![mc_reg],
    };
    let mut ssa_mc = vec![String::from("%arg0"), String::from("%arg1")];
    let mut tmp_mc = 0_usize;
    let mut out_mc = String::new();
    let consumer_op = V6OpNode {
        name: String::from("stablehlo.negate"),
        dict_attr_idx: None,
        prop_idx: None,
        result_types: vec![3],
        operands: vec![2],
        regions: vec![V6Region {
            is_isolated: false,
            arg_types: Vec::new(),
            ops: vec![V6OpNode {
                name: String::from("stablehlo.add"),
                dict_attr_idx: None,
                prop_idx: None,
                result_types: vec![3],
                operands: vec![2, 99],
                regions: Vec::new(),
            }],
        }],
    };
    emit_v6_ops(
        &[mc_multi_op, consumer_op],
        &rg_tables,
        &mut ssa_mc,
        &mut tmp_mc,
        2,
        &mut out_mc,
    );
    assert!(out_mc.contains("%mc_out0_0 = stablehlo.custom_call @SPMDShardToFullShape"));
    assert!(out_mc.contains("%mc_out0_1 = stablehlo.custom_call @SPMDShardToFullShape"));

    // 6. FP8 VHLO type tags (`6`, `7`, `27`, `28`, `29`), `stablehlo.composite`, `DotDims` (< 5 props), and `extract_collective_replica_groups_attr` edges
    for (fp8_tag, expected_fp8) in [
        (6_u64, "f8E4M3FN"),
        (7_u64, "f8E5M2"),
        (27_u64, "f8E4M3FNUZ"),
        (28_u64, "f8E5M2FNUZ"),
        (29_u64, "f8E4M3B11FNUZ"),
    ] {
        assert_eq!(
            decode_v6_type("vhlo", &uv(fp8_tag)),
            RawV6Type::Float(expected_fp8)
        );
    }
    let edge_rg_tables = V6Tables {
        attrs: vec![
            RawV6Attr::SdyMeshAxis(String::from("x"), 2), // 0
            RawV6Attr::SdyMesh(vec![0, 99]),              // 1: valid + invalid axis idx
            RawV6Attr::Str(String::from("other")),        // 2
            RawV6Attr::AxisRef { name_attr_idx: 99 },     // 3: invalid name_attr_idx
            RawV6Attr::SdyAxisRef(String::from("x")),     // 4: SdyAxisRef arm
            RawV6Attr::Array(vec![3, 4, 99]),             // 5: mixed AxisRef / SdyAxisRef / unknown
            RawV6Attr::ReplicaGroupMeshAxes {
                mesh_attr_idx: 99,
                axes_attr_idx: 5,
            }, // 6: empty mesh_name ("")
            RawV6Attr::ReplicaGroupMeshAxes {
                mesh_attr_idx: 2,
                axes_attr_idx: 99,
            }, // 7: non-Array axes_attr_idx + fallback unnamed SdyMesh
            RawV6Attr::SdyAxisRef(String::from("missing")), // 8
            RawV6Attr::Array(vec![8]),                    // 9
            RawV6Attr::ReplicaGroupMeshAxes {
                mesh_attr_idx: 99,
                axes_attr_idx: 9,
            }, // 10: empty groups (`m_cnt == 0`)
            RawV6Attr::DenseElements(99, Vec::new()),     // 11: bad ty_idx
            RawV6Attr::DenseElements(0, Vec::new()),      // 12: 1D tensor (`dims.len() != 2`)
            RawV6Attr::DenseElements(1, Vec::new()),      // 13: 2D float tensor (non-Int)
            RawV6Attr::DenseElements(2, Vec::new()), // 14: 2D `0x2` int tensor (`expected == 0`)
            RawV6Attr::DenseElements(3, Vec::new()), // 15: 2D `2x2` int tensor with empty vals
            RawV6Attr::Dict(vec![(2, 2)]), // 16: dict without "replica_groups" / "decomposition"
            RawV6Attr::Str(String::from("decomposition")), // 17
            RawV6Attr::Str(String::from("chlo.erf.impl_0")), // 18
            RawV6Attr::Str(String::new()), // 19: empty string
            RawV6Attr::Dict(vec![(17, 18)]), // 20: dict with valid "decomposition"
            RawV6Attr::Dict(vec![(17, 19)]), // 21: dict with empty "decomposition"
            RawV6Attr::Dict(vec![(17, 1)]), // 22: dict with non-string "decomposition"
            RawV6Attr::DotDims(vec![0], vec![0], vec![1], vec![1]), // 23: DotDims
        ],
        types: vec![
            RawV6Type::Tensor(vec![2], 4),    // 0: 1D int
            RawV6Type::Tensor(vec![2, 2], 5), // 1: 2D float
            RawV6Type::Tensor(vec![0, 2], 4), // 2: 0x2 int
            RawV6Type::Tensor(vec![2, 2], 4), // 3: 2x2 int
            RawV6Type::Int(64, 0),            // 4
            RawV6Type::Float("f32"),          // 5
        ],
        props: vec![
            vec![1],     // 0: unnamed SdyMesh (`len == 1`)
            vec![1, 2],  // 1: named SdyMesh @other
            vec![18],    // 2: composite prop `.impl`
            vec![2],     // 3: composite prop fallback non-`.impl`
            vec![19, 1], // 4: composite prop empty/non-str
            vec![23],    // 5: short dot_general with DotDims
        ],
    };
    assert!(
        edge_rg_tables
            .extract_collective_replica_groups_attr(&[6], Some(16))
            .is_some()
    );
    assert!(
        edge_rg_tables
            .extract_collective_replica_groups_attr(&[7], None)
            .is_some()
    );
    assert!(
        edge_rg_tables
            .extract_collective_replica_groups_attr(
                &[10, (11 << 1) | 1, 12, (13 << 1) | 1, 14, (15 << 1) | 1],
                None,
            )
            .is_none()
    );
    let no_mesh_tables = V6Tables {
        attrs: edge_rg_tables.attrs.clone(),
        types: Vec::new(),
        props: vec![vec![2]],
    };
    assert!(
        no_mesh_tables
            .extract_collective_replica_groups_attr(&[6], None)
            .is_none()
    );

    let comp_ops = vec![
        V6OpNode {
            name: String::from("stablehlo.composite"),
            dict_attr_idx: None,
            prop_idx: Some(2),
            result_types: vec![1],
            operands: vec![0],
            regions: Vec::new(),
        },
        V6OpNode {
            name: String::from("stablehlo.composite"),
            dict_attr_idx: None,
            prop_idx: Some(3),
            result_types: vec![1, 1],
            operands: vec![0],
            regions: Vec::new(),
        },
        V6OpNode {
            name: String::from("stablehlo.composite"),
            dict_attr_idx: Some(20),
            prop_idx: Some(4),
            result_types: vec![1],
            operands: vec![0],
            regions: Vec::new(),
        },
        V6OpNode {
            name: String::from("stablehlo.composite"),
            dict_attr_idx: Some(21),
            prop_idx: None,
            result_types: vec![1],
            operands: vec![0],
            regions: Vec::new(),
        },
        V6OpNode {
            name: String::from("stablehlo.composite"),
            dict_attr_idx: Some(22),
            prop_idx: None,
            result_types: vec![1],
            operands: vec![0],
            regions: Vec::new(),
        },
        V6OpNode {
            name: String::from("stablehlo.composite"),
            dict_attr_idx: Some(16),
            prop_idx: None,
            result_types: vec![1],
            operands: vec![0],
            regions: Vec::new(),
        },
        V6OpNode {
            name: String::from("stablehlo.dot_general"),
            dict_attr_idx: None,
            prop_idx: Some(5),
            result_types: vec![1],
            operands: vec![0, 0],
            regions: Vec::new(),
        },
        V6OpNode {
            name: String::from("stablehlo.broadcast"),
            dict_attr_idx: None,
            prop_idx: None,
            result_types: vec![5],
            operands: vec![0],
            regions: Vec::new(),
        },
    ];
    let mut comp_ssa = vec![String::from("%arg0")];
    let mut comp_tmp = 0_usize;
    let mut comp_out = String::new();
    emit_v6_ops(
        &comp_ops,
        &edge_rg_tables,
        &mut comp_ssa,
        &mut comp_tmp,
        2,
        &mut comp_out,
    );
    assert!(comp_out.contains("func.call @chlo.erf.impl_0(%arg0)"));
    assert!(comp_out.contains("func.call @other(%arg0)"));
    assert!(comp_out.contains("func.call @helper(%arg0)"));
    assert!(comp_out.contains("lhs_batching_dimensions = [0]"));

    let don_tables = V6Tables {
        attrs: vec![
            RawV6Attr::Str(String::from("tf.aliasing_output")),
            RawV6Attr::Int(0),
            RawV6Attr::Str(String::from("jax.buffer_donor")),
            RawV6Attr::Int(-1),
            RawV6Attr::Int(0),
            RawV6Attr::Dict(vec![(0, 1), (0, 0), (2, 3), (2, 4), (1, 1)]),
            RawV6Attr::Array(vec![5]),
            RawV6Attr::Str(String::from("arg_attrs")),
            RawV6Attr::Dict(vec![(7, 6)]),
            RawV6Attr::Dict(vec![(7, 0)]),
            RawV6Attr::TypeRef(1),
            RawV6Attr::Str(String::from("main")),
        ],
        types: vec![
            RawV6Type::Tensor(vec![4], 2),
            RawV6Type::Func(vec![0], vec![0]),
            RawV6Type::Float("f32"),
        ],
        props: vec![vec![0, 10, 0, 11]],
    };
    let mut parts = Vec::new();
    don_tables.append_arg_donation_attrs(0, &mut parts);
    assert_eq!(parts, [] as [String; 0]);
    don_tables.append_arg_donation_attrs(5, &mut parts);
    assert_eq!(
        parts,
        vec![
            String::from("tf.aliasing_output = 0 : i32"),
            String::from("jax.buffer_donor = true"),
        ]
    );
    let root_with_dict_arg_attrs = V6OpNode {
        name: String::from("builtin.module"),
        dict_attr_idx: None,
        prop_idx: None,
        result_types: Vec::new(),
        operands: Vec::new(),
        regions: vec![V6Region {
            is_isolated: true,
            arg_types: Vec::new(),
            ops: vec![
                V6OpNode {
                    name: String::from("func.func"),
                    dict_attr_idx: Some(8),
                    prop_idx: Some(0),
                    result_types: Vec::new(),
                    operands: Vec::new(),
                    regions: Vec::new(),
                },
                V6OpNode {
                    name: String::from("func.func"),
                    dict_attr_idx: Some(9),
                    prop_idx: Some(0),
                    result_types: Vec::new(),
                    operands: Vec::new(),
                    regions: Vec::new(),
                },
            ],
        }],
    };
    let rendered_don = render_v6_module_text(&don_tables, &root_with_dict_arg_attrs);
    assert!(rendered_don.contains("tf.aliasing_output = 0 : i32"));
    assert!(rendered_don.contains("jax.buffer_donor = true"));

    for (asm_bytes, expected) in [
        (&b"f8E5M2\0"[..], "f8E5M2"),
        (&b"f8E4M3FN\0"[..], "f8E4M3FN"),
        (&b"f8E5M2FNUZ\0"[..], "f8E5M2FNUZ"),
        (&b"f8E4M3FNUZ\0"[..], "f8E4M3FNUZ"),
        (&b"f8E4M3B11FNUZ\0"[..], "f8E4M3B11FNUZ"),
        (&b"bf16\0"[..], "bf16"),
        (&b"f16\0"[..], "f16"),
        (&b"f64\0"[..], "f64"),
        (&b"f32\0"[..], "f32"),
        (&[0xFF_u8][..], "f32"),
    ] {
        assert_eq!(
            decode_v6_asm_type_fallback(asm_bytes),
            RawV6Type::Float(expected)
        );
    }
    for (btag, expected) in [
        (21_u64, "f32"),
        (22_u64, "f8E5M2"),
        (23_u64, "f8E4M3FN"),
        (24_u64, "f8E4M3FN"),
        (25_u64, "f8E5M2FNUZ"),
        (26_u64, "f8E4M3FNUZ"),
        (27_u64, "f8E4M3B11FNUZ"),
    ] {
        assert_eq!(
            decode_v6_type("builtin", &uv(btag)),
            RawV6Type::Float(expected)
        );
    }

    // Cover `tag == 20` scalable vector type branch (`283:16 T`) and non-custom Section 3 type (`3354:12 F`)
    let mut scalable_vec_payload = uv(20);
    scalable_vec_payload.extend(uv(0));
    scalable_vec_payload.extend(uv(1));
    scalable_vec_payload.extend(uv(8));
    scalable_vec_payload.extend(uv(0));
    assert_eq!(
        decode_v6_type("builtin", &scalable_vec_payload),
        RawV6Type::Tensor(vec![4], 0)
    );

    let mut non_cust_ty = MLIR_BYTECODE_MAGIC.to_vec();
    non_cust_ty.extend(uv(5));
    non_cust_ty.extend_from_slice(b"MLIR20\0");
    let s0_nc = {
        let mut b = uv(2);
        b.extend(uv(15));
        b.extend(uv(8));
        b.extend_from_slice(b"builtin\0builtin.module\0");
        b
    };
    let s1_nc = {
        let mut b = uv(1);
        b.extend(uv(0));
        b.extend(uv(1));
        b.extend(uv(0));
        b.extend(uv(1));
        b.extend(uv(2));
        b
    };
    let s2_nc = b"f8E4M3FN\0".to_vec();
    let s3_nc = {
        let mut b = uv(0);
        b.extend(uv(1));
        b.extend(uv(0));
        b.extend(uv(1));
        b.extend(uv((s2_nc.len() as u64) << 1)); // `is_cust == false`
        b
    };
    let mut s4_nc = uv(0);
    s4_nc.extend(uv(0));
    s4_nc.push(0x00);
    s4_nc.extend(uv(0));
    non_cust_ty.extend(build_section(0, &s0_nc, None));
    non_cust_ty.extend(build_section(1, &s1_nc, None));
    non_cust_ty.extend(build_section(2, &s2_nc, None));
    non_cust_ty.extend(build_section(3, &s3_nc, None));
    non_cust_ty.extend(build_section(4, &s4_nc, None));
    assert!(decode_llvm_mlir_v6_to_text(&non_cust_ty).is_some());

    // Cover `stablehlo.sort` >3-op total-order comparator compaction (`fast_cmp_dir`) and fallbacks
    let sort_tables = V6Tables {
        attrs: vec![
            RawV6Attr::Int(0),
            RawV6Attr::CmpDir("EQ"),
            RawV6Attr::CmpDir("LT"),
            RawV6Attr::CmpDir("GT"),
        ],
        types: vec![
            RawV6Type::Float("f32"),
            RawV6Type::Tensor(vec![], 0),
            RawV6Type::Int(1, 0),
            RawV6Type::Tensor(vec![], 2),
            RawV6Type::Tensor(vec![4], 0),
        ],
        props: vec![
            vec![u64::MAX, 0, 1], // out-of-range, non-CmpDir `Int(0)`, `CmpDir("EQ")`
            vec![2],              // direct `CmpDir("LT")` (`(pv & 1) == 0`)
            vec![7], // shifted `(7 >> 1) == 3` -> `CmpDir("GT")` (`direct` out-of-range)
        ],
    };
    let mk_cmp = |p: Option<usize>| V6OpNode {
        name: String::from("stablehlo.compare"),
        dict_attr_idx: None,
        prop_idx: p,
        result_types: vec![3],
        operands: vec![0, 1],
        regions: Vec::new(),
    };
    let mk_ret = || V6OpNode {
        name: String::from("stablehlo.return"),
        dict_attr_idx: None,
        prop_idx: None,
        result_types: Vec::new(),
        operands: vec![0],
        regions: Vec::new(),
    };
    let sort_ops = vec![
        // 1. Direct `CmpDir("LT")` after skipping `prop_idx: None` and `CmpDir("EQ")`
        V6OpNode {
            name: String::from("stablehlo.sort"),
            dict_attr_idx: None,
            prop_idx: None,
            result_types: vec![4],
            operands: vec![0],
            regions: vec![V6Region {
                is_isolated: false,
                arg_types: vec![1, 1],
                ops: vec![mk_cmp(None), mk_cmp(Some(0)), mk_cmp(Some(1)), mk_ret()],
            }],
        },
        // 2. Shifted `CmpDir("GT")` (`(pv & 1) != 0`)
        V6OpNode {
            name: String::from("stablehlo.sort"),
            dict_attr_idx: None,
            prop_idx: None,
            result_types: vec![4],
            operands: vec![0],
            regions: vec![V6Region {
                is_isolated: false,
                arg_types: vec![1, 1],
                ops: vec![mk_ret(), mk_ret(), mk_cmp(Some(2)), mk_ret()],
            }],
        },
        // 3. Fallback: `reg.ops.len() > 3` && `reg.arg_types.len() >= 2` but only `CmpDir("EQ")`
        V6OpNode {
            name: String::from("stablehlo.sort"),
            dict_attr_idx: None,
            prop_idx: None,
            result_types: vec![4],
            operands: vec![0],
            regions: vec![V6Region {
                is_isolated: false,
                arg_types: vec![1, 1],
                ops: vec![mk_cmp(Some(0)), mk_ret(), mk_ret(), mk_ret()],
            }],
        },
        // 4. Fallback: `reg.ops.len() > 3` but `reg.arg_types.len() < 2`
        V6OpNode {
            name: String::from("stablehlo.sort"),
            dict_attr_idx: None,
            prop_idx: None,
            result_types: vec![4],
            operands: vec![0],
            regions: vec![V6Region {
                is_isolated: false,
                arg_types: vec![1],
                ops: vec![mk_cmp(Some(1)), mk_ret(), mk_ret(), mk_ret()],
            }],
        },
    ];
    let mut sort_ssa = vec![String::from("%arg0")];
    let mut sort_tmp = 0_usize;
    let mut sort_out = String::new();
    emit_v6_ops(
        &sort_ops,
        &sort_tables,
        &mut sort_ssa,
        &mut sort_tmp,
        2,
        &mut sort_out,
    );
    assert!(sort_out.contains("stablehlo.compare LT, %sc_lhs, %sc_rhs"));
    assert!(sort_out.contains("stablehlo.compare GT, %sc_lhs, %sc_rhs"));

    // Cover 5/6/7-property `func.func` visibility & `sym_name` layouts + 3-prop `[0, DotDims, 0]` `dot_general`.
    let fn_vis_tables = V6Tables {
        attrs: vec![
            RawV6Attr::Int(0),
            RawV6Attr::Str(String::from("shadowed_non_vis_at_idx_1")),
            RawV6Attr::Str(String::from("tril")),
            RawV6Attr::Str(String::from("private")),
            RawV6Attr::TypeRef(1),
            RawV6Attr::Str(String::from("public")),
            RawV6Attr::Str(String::from("nested")),
            RawV6Attr::DotDims(vec![0, 1], vec![0, 1], vec![3], vec![3]),
            RawV6Attr::Str(String::from("chlo.erf.impl_0")),
            RawV6Attr::Str(String::from("chlo.erfc.impl_0")),
            RawV6Attr::Str(String::from("chlo.sinh.impl_0")),
            RawV6Attr::Str(String::from("chlo.cosh.impl_0")),
        ],
        types: vec![RawV6Type::Float("f32"), RawV6Type::Func(vec![0], vec![0])],
        props: vec![
            vec![0, 4, 0, 0, 2, 1, 3],
            vec![0, 4, 0, 0, 2, (3 << 1) | 1, 0],
            vec![0, 4, 2, 1, (3 << 1) | 1],
            vec![0, 4, 0, 2, 3],
            vec![0, 4, 0, 2, 5],
            vec![0, 4, 0, 2, 6],
            vec![0, 4, 0, 2, (6 << 1) | 1],
            vec![0, 4, 2, 1, 4],
            vec![0, 7, 0],
            vec![0, 4, 0, 8, 3],
            vec![0, 4, 0, 9, 3],
            vec![0, 4, 0, 10, 3],
            vec![0, 4, 0, 11, 3],
        ],
    };
    let mk_fn = |p_idx: usize| V6OpNode {
        name: String::from("func.func"),
        dict_attr_idx: None,
        prop_idx: Some(p_idx),
        result_types: Vec::new(),
        operands: Vec::new(),
        regions: vec![V6Region {
            is_isolated: true,
            arg_types: vec![0, 0],
            ops: vec![
                V6OpNode {
                    name: String::from("stablehlo.dot_general"),
                    dict_attr_idx: None,
                    prop_idx: Some(8),
                    result_types: vec![0],
                    operands: vec![0, 1],
                    regions: Vec::new(),
                },
                mk_ret(),
            ],
        }],
    };
    let vis_mod = V6OpNode {
        name: String::from("builtin.module"),
        dict_attr_idx: None,
        prop_idx: None,
        result_types: Vec::new(),
        operands: Vec::new(),
        regions: vec![V6Region {
            is_isolated: true,
            arg_types: Vec::new(),
            ops: [0, 1, 2, 3, 4, 5, 6, 7, 9, 10, 11, 12]
                .into_iter()
                .map(mk_fn)
                .collect(),
        }],
    };
    let vis_txt = render_v6_module_text(&fn_vis_tables, &vis_mod);
    assert!(vis_txt.contains("func.func private @tril("));
    assert!(vis_txt.contains("lhs_batching_dimensions = [0, 1]"));
    assert!(vis_txt.contains("%0 = chlo.erf %arg0 : f32 -> f32"));
    assert!(vis_txt.contains("%0 = chlo.erfc %arg0 : f32 -> f32"));
    assert!(vis_txt.contains("%0 = chlo.sinh %arg0 : f32 -> f32"));
    assert!(vis_txt.contains("%0 = chlo.cosh %arg0 : f32 -> f32"));
}
