//! Unit tests for MLIR v6 containers, Mosaic v0 kernels, and dense header branches.
#![allow(clippy::too_many_lines)]

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

#[test]
#[allow(clippy::too_many_lines)]
fn test_llvm_v6_container_mosaic_v0_and_compiled_program() {
    // Negative container headers
    assert_eq!(decode_llvm_mlir_v6_to_text(b"not_mlir"), None);
    assert_eq!(decode_llvm_mlir_v6_to_text(b"ML\xefR"), None);
    assert_eq!(decode_llvm_mlir_v6_to_text(b"ML\xefR\x0dno_nul"), None);
    assert_eq!(decode_llvm_mlir_v6_to_text(b"ML\xefR\x05MLIR19\0"), None);
    assert_eq!(
        decode_llvm_mlir_v6_to_text(b"ML\xefR\x0dUnknownProd\0"),
        None
    );
    assert_eq!(decode_llvm_mlir_v6_to_text(b"ML\xefR\x0d\xff\0"), None);

    // Build a v0 `MLIR20` Mosaic container exercising EVERY Mosaic op in `try_emit_mosaic_custom_call`
    let m_strings = [
        "builtin",
        "func",
        "vector",
        "arith",
        "tpu",
        "module",
        "func",
        "load",
        "store",
        "constant",
        "broadcast",
        "addf",
        "subf",
        "mulf",
        "divf",
        "matmul",
        "return",
        "noop",
        "val_key",
    ];
    let m_dialects: &[DialectTestSpec<'_>] = &[
        ("builtin", None, &["module"]),
        ("func", None, &["func", "return"]),
        ("vector", None, &["load", "broadcast", "store"]),
        ("arith", None, &["constant", "addf", "subf", "mulf", "divf"]),
        ("tpu", None, &["matmul", "noop"]),
    ];
    // Mosaic types: 0=f32, 1=f64, 2=bf16, 3=i32, 4=index, 5=tensor<4xf32>
    let m_types = vec![
        (0, uv(99)),                                // 0: f32
        (0, uv(6)),                                 // 1: f64
        (0, uv(3)),                                 // 2: bf16
        (0, [uv(0), uv(32 << 2)].concat()),         // 3: i32
        (0, uv(1)),                                 // 4: index
        (0, [uv(13), slist(&[4]), uv(0)].concat()), // 5: tensor<4xf32>
    ];
    // Mosaic attrs:
    // 0: FloatBits(f32=0, 2.0), 1: FloatBits(f64=1, 3.0), 2: FloatBits(bf16=2, 0x4000),
    // 3: DenseElements(5, 4xf32), 4: Int(7), 5: Unit, 6: Str("val_key"), 7: Dict([(6, 0)])
    #[allow(clippy::cast_possible_wrap)]
    let m_attrs = vec![
        (
            0,
            true,
            [uv(9), uv(0), sv(i64::from(2.0_f32.to_bits()))].concat(),
        ),
        (
            0,
            true,
            [uv(9), uv(1), sv(3.0_f64.to_bits() as i64)].concat(),
        ),
        (0, true, [uv(9), uv(2), sv(0x4000)].concat()),
        (
            0,
            true,
            [uv(18), uv(5), uv(16), [1.0_f32.to_le_bytes(); 4].concat()].concat(),
        ),
        (0, true, [uv(8), uv(3), sv(7)].concat()),
        (0, false, vec![]),
        (0, true, [uv(2), uv(18)].concat()),
        (0, true, [uv(1), uv(1), uv(6), uv(0)].concat()),
    ];
    let m_props = vec![vec![1], vec![2], vec![3], vec![4], vec![5]];

    let mk_mop =
        |op_id: u64, dict: Option<u64>, prop: Option<u64>, rts: &[u64], opnds: &[u64]| -> Vec<u8> {
            let mut b = uv(op_id);
            let mut mask = 0_u8;
            if dict.is_some() {
                mask |= 0x01;
            }
            if !rts.is_empty() {
                mask |= 0x02;
            }
            if !opnds.is_empty() {
                mask |= 0x04;
            }
            if prop.is_some() {
                mask |= 0x40;
            }
            b.push(mask);
            b.extend(uv(0));
            if let Some(d) = dict {
                b.extend(uv(d));
            }
            if let Some(p) = prop {
                b.extend(uv(p));
            }
            if !rts.is_empty() {
                b.extend(ulist(rts));
            }
            if !opnds.is_empty() {
                b.extend(ulist(opnds));
            }
            b
        };
    // Op IDs in m_dialects: 0=builtin.module, 1=func.func, 2=func.return,
    // 3=vector.load, 4=vector.broadcast, 5=vector.store,
    // 6=arith.constant, 7=arith.addf, 8=arith.subf, 9=arith.mulf, 10=arith.divf,
    // 11=tpu.matmul, 12=tpu.noop
    // Note: in v0 (`ver < 5`), `prop_idx` is not read from `mask & 0x40`, so use v5 for Mosaic or dict_attr_idx!
    // `parse_mlir_bytecode_container` accepts v5 with `MLIR20` as well! Let's build Mosaic as v5 so BOTH `prop_idx` AND `dict_attr_idx` are tested, AND build a minimal v0 Mosaic container for `ver == 0`!
    let mut fn_ops_bytes = Vec::new();
    let fn_ops_list = [
        mk_mop(3, None, None, &[5], &[0]),       // vector.load %arg0
        mk_mop(6, Some(7), None, &[0], &[]),     // arith.constant via dict -> FloatBits f32
        mk_mop(6, None, Some(0), &[1], &[]),     // arith.constant -> FloatBits f64
        mk_mop(6, None, Some(1), &[2], &[]),     // arith.constant -> FloatBits bf16
        mk_mop(6, None, Some(2), &[5], &[]),     // arith.constant -> DenseElements
        mk_mop(6, None, Some(3), &[5], &[]),     // arith.constant -> Int with tensor<...>
        mk_mop(6, None, Some(3), &[4], &[]),     // arith.constant -> Int with index
        mk_mop(6, None, Some(3), &[3], &[]),     // arith.constant -> Int with i32
        mk_mop(6, None, Some(4), &[3], &[]),     // arith.constant -> Opaque fallback
        mk_mop(4, None, None, &[5], &[3]),       // vector.broadcast
        mk_mop(7, None, None, &[5], &[2, 11]),   // arith.addf
        mk_mop(8, None, None, &[5], &[12, 11]),  // arith.subf
        mk_mop(9, None, None, &[5], &[13, 11]),  // arith.mulf
        mk_mop(10, None, None, &[5], &[14, 11]), // arith.divf
        mk_mop(11, None, None, &[5], &[15, 11]), // tpu.matmul
        mk_mop(12, None, None, &[5], &[16]),     // generic tpu.noop
        mk_mop(5, None, None, &[], &[17, 1]),    // vector.store
        mk_mop(2, None, None, &[], &[]),         // func.return
    ];
    for ob in &fn_ops_list {
        fn_ops_bytes.extend_from_slice(ob);
    }
    // fn_reg: 1 block, nv=20, nops=fn_ops_list.len(), has_args=1 (2 memref args)
    let mut fn_reg = uv(1);
    fn_reg.extend(uv(20));
    fn_reg.extend(uv(((fn_ops_list.len() as u64) << 1) | 1));
    fn_reg.extend(uv(2)); // 2 args
    fn_reg.extend(uv(5 << 1));
    fn_reg.extend(uv(5 << 1));
    fn_reg.push(0); // u_flag
    fn_reg.extend(fn_ops_bytes);

    let mut fn_op = uv(1); // func.func
    fn_op.push(0x10);
    fn_op.extend(uv(0));
    fn_op.extend(uv(2)); // 1 non-isolated region
    fn_op.extend(fn_reg);

    let mut mod_reg = uv(1);
    mod_reg.extend(uv(0));
    mod_reg.extend(uv(1 << 1)); // 1 op, no args
    mod_reg.extend(fn_op);

    let mut root_ir = uv(0); // builtin.module
    root_ir.push(0x10);
    root_ir.extend(uv(0));
    root_ir.extend(uv(2));
    root_ir.extend(mod_reg);

    let mosaic_v5 = build_container(
        5, "MLIR20", &m_strings, m_dialects, &m_attrs, &m_types, &m_props, &root_ir, false,
    );
    let mosaic_b64 = b64_encode(&mosaic_v5);

    // Also test v0 Mosaic with 0 memref args (`num_memref_args == 0` -> returns `None`)
    let empty_fn_reg = [uv(1), uv(0), uv(0)].concat();
    let empty_fn_op = [uv(1), vec![0x10], uv(0), uv(2), empty_fn_reg].concat();
    let empty_mod_reg = [uv(1), uv(0), uv(2), empty_fn_op].concat();
    let empty_root = [uv(0), vec![0x10], uv(0), uv(2), empty_mod_reg].concat();
    let mosaic_v0_zero_args = build_container(
        0,
        "MLIR19",
        &["builtin", "func", "module", "func"],
        &[("builtin", None, &["module"]), ("func", None, &["func"])],
        &[],
        &[],
        &[],
        &empty_root,
        false,
    );
    let zero_args_cfg = format!("{{\"body\":\"{}\"}}", b64_encode(&mosaic_v0_zero_args));
    let mut tmp = 0_usize;
    let mut zero_out = String::new();
    assert_eq!(
        try_emit_mosaic_custom_call(
            &zero_args_cfg,
            &[],
            "",
            "tensor<4xf32>",
            "",
            &mut tmp,
            &mut zero_out
        ),
        None
    );

    // Verify `promote_mosaic_tile_type` and gridded Mosaic leading scalar `i32` index skipping.
    assert_eq!(
        promote_mosaic_tile_type("tensor<4xf32>", "tensor<8xf32>"),
        "tensor<8xf32>"
    );
    assert_eq!(
        promote_mosaic_tile_type("tensor<4xi32>", "tensor<8xf32>"),
        "tensor<4xi32>"
    );
    let grid_fn_ops = [
        mk_mop(3, None, None, &[5], &[1]), // vector.load %arg1 (after i32 %arg0)
        mk_mop(7, None, None, &[5], &[3, 3]), // arith.addf %v0, %v0 -> promoted to tensor<8xf32>
        mk_mop(5, None, None, &[], &[4, 2]), // vector.store %sum, %arg2
        mk_mop(2, None, None, &[], &[]),   // func.return
    ];
    let mut grid_fn_reg = uv(1);
    grid_fn_reg.extend(uv(6));
    grid_fn_reg.extend(uv(((grid_fn_ops.len() as u64) << 1) | 1));
    grid_fn_reg.extend(uv(3)); // 3 args: i32 grid index + 2 memref<4xf32>
    grid_fn_reg.extend(uv(3 << 1));
    grid_fn_reg.extend(uv(5 << 1));
    grid_fn_reg.extend(uv(5 << 1));
    grid_fn_reg.push(0);
    for ob in &grid_fn_ops {
        grid_fn_reg.extend_from_slice(ob);
    }
    let grid_fn_op = [uv(1), vec![0x10], uv(0), uv(2), grid_fn_reg].concat();
    let grid_mod_reg = [uv(1), uv(0), uv(2), grid_fn_op].concat();
    let grid_root = [uv(0), vec![0x10], uv(0), uv(2), grid_mod_reg].concat();
    let grid_mosaic = build_container(
        5, "MLIR20", &m_strings, m_dialects, &m_attrs, &m_types, &m_props, &grid_root, false,
    );
    let grid_cfg = format!("{{\"body\":\"{}\"}}", b64_encode(&grid_mosaic));
    let mut grid_out = String::new();
    assert_eq!(
        try_emit_mosaic_custom_call(
            &grid_cfg,
            &[String::from("%x_grid")],
            "%r_grid = ",
            "tensor<8xf32>",
            "",
            &mut tmp,
            &mut grid_out,
        ),
        Some(true)
    );
    assert!(grid_out.contains("stablehlo.add %x_grid, %x_grid : tensor<8xf32>"));

    // Now build a full v6 `StableHLO` container with:
    // - aligned Section 0 (`0x80`), dialect inline version (`dv & 1`), `vhlo` (`func_v1`, `call_v1`, `add_v1`) + `builtin` (`module`) + `stablehlo` (`custom_call`, `return`)
    // - `SymRefAttrIdx` pointing to `Str` AND `SymRefAttrIdx` pointing to non-Str (string-table fallback)
    // - module `mhlo.num_partitions`, `mhlo.num_replicas`, `res_attrs` `mhlo.sharding`
    // - 3 `func.func`s (private 0-result, public 1-result calling Mosaic `tpu_custom_call`, public 2-result) + 1 non-`func.func` op in module
    let v6_strings = [
        "builtin",
        "vhlo",
        "stablehlo",
        "func",
        "module",
        "func_v1",
        "call_v1",
        "add_v1",
        "custom_call",
        "func.return",
        "my_mod",
        "mhlo.num_partitions",
        "mhlo.num_replicas",
        "mhlo.sharding",
        "{devices=[2,2]<=[4]}",
        "helper",
        "private",
        "main",
        "two_out",
        "tpu_custom_call",
    ];
    let mosaic_json = format!("{{\"custom_call_config\":{{\"body\":\"{mosaic_b64}\"}}}}");
    let mut dyn_strings: Vec<&str> = v6_strings.to_vec();
    dyn_strings.push(&mosaic_json);

    let v6_dialects: &[DialectTestSpec<'_>] = &[
        ("builtin", Some(&[1, 0]), &["module"]),
        ("vhlo", None, &["func_v1", "call_v1", "add_v1"]),
        ("stablehlo", None, &["custom_call"]),
        ("func", None, &["func.return"]),
    ];
    // Types: 0=f32, 1=tensor<4xf32>, 2=()->(), 3=(tensor<4xf32>)->(tensor<4xf32>), 4=(tensor<4xf32>)->(tensor<4xf32>, tensor<4xf32>)
    let v6_types = vec![
        (0, uv(99)),
        (0, [uv(13), slist(&[4]), uv(0)].concat()),
        (0, [uv(2), ulist(&[]), ulist(&[])].concat()),
        (0, [uv(2), ulist(&[1]), ulist(&[1])].concat()),
        (0, [uv(2), ulist(&[1]), ulist(&[1, 1])].concat()),
    ];
    // Attrs:
    // 0: Str("my_mod")
    // 1: Str("mhlo.num_partitions")
    // 2: Str("mhlo.num_replicas")
    // 3: Int(4)
    // 4: Int(1)
    // 5: Dict([(1, 3), (2, 4)])  -- module dict
    // 6: Str("mhlo.sharding")
    // 7: Str("{devices=[2,2]<=[4]}")
    // 8: Dict([(6, 7)])
    // 9: Array([8])              -- res_attrs sharding
    // 10: Str("helper")
    // 11: Str("private")
    // 12: Str("main")
    // 13: Str("two_out")
    // 14: TypeRef(2)             -- ()->()
    // 15: TypeRef(3)             -- (tensor<4xf32>)->(tensor<4xf32>)
    // 16: TypeRef(4)             -- (tensor<4xf32>)->(tensor<4xf32>, tensor<4xf32>)
    // 17: SymRefAttrIdx(10)      -- resolves via Str("helper")
    // 18: SymRefAttrIdx(3)       -- target attr 3 is Int(4), resolves via strings[3]
    // 19: Str("tpu_custom_call")
    // 20: Str(mosaic_json)
    let v6_attrs = vec![
        (0, true, [uv(2), uv(10)].concat()),
        (0, true, [uv(2), uv(11)].concat()),
        (0, true, [uv(2), uv(12)].concat()),
        (0, true, [uv(8), uv(0), sv(4)].concat()),
        (0, true, [uv(8), uv(0), sv(1)].concat()),
        (0, true, [uv(1), uv(2), uv(1), uv(3), uv(2), uv(4)].concat()),
        (0, true, [uv(2), uv(13)].concat()),
        (0, true, [uv(2), uv(14)].concat()),
        (0, true, [uv(1), uv(1), uv(6), uv(7)].concat()),
        (0, true, [uv(0), ulist(&[8])].concat()),
        (0, true, [uv(2), uv(15)].concat()),
        (0, true, [uv(2), uv(16)].concat()),
        (0, true, [uv(2), uv(17)].concat()),
        (0, true, [uv(2), uv(18)].concat()),
        (0, true, [uv(6), uv(2)].concat()),
        (0, true, [uv(6), uv(3)].concat()),
        (0, true, [uv(6), uv(4)].concat()),
        (0, true, [uv(4), uv(10)].concat()),
        (0, true, [uv(4), uv(3)].concat()),
        (0, true, [uv(2), uv(19)].concat()),
        (0, true, [uv(2), uv(20)].concat()),
    ];
    // Props:
    // 0: module props [(0 << 1) | 1] -> "my_mod"
    // 1: helper func props [0, 14, 0, 10, (11 << 1) | 1] (private, ()->())
    // 2: main func props [0, 15, (9 << 1) | 1, 12, 0] (public, shifted res_attrs=9, (tensor<4xf32>)->tensor<4xf32>)
    // 3: two_out func props [0, 16, 9, 13] (public, direct res_attrs=9, 2 outputs)
    // 4: tpu_custom_call props [0, 20, 19] (mosaic_json, "tpu_custom_call")
    // 5: call_v1 props [17]
    let v6_props = vec![
        vec![1],
        vec![0, 14, 0, 10, (11 << 1) | 1],
        vec![0, 15, (9 << 1) | 1, 12, 0],
        vec![0, 16, 9, 13],
        vec![0, 20, 19],
        vec![17],
    ];
    // Ops in v6_dialects: 0=builtin.module, 1=func.func, 2=func.call, 3=stablehlo.add, 4=stablehlo.custom_call, 5=func.return
    let f_helper = {
        let ret = mk_mop(5, None, None, &[], &[]);
        let reg = [uv(1), uv(0), uv(1 << 1), ret].concat();
        let mut f = uv(1);
        f.push(0x10 | 0x40);
        f.extend(uv(0));
        f.extend(uv(1)); // prop 1
        f.extend(uv(2));
        f.extend(reg);
        f
    };
    let f_main = {
        let ccall = mk_mop(4, None, Some(4), &[1], &[0]);
        let ret = mk_mop(5, None, None, &[], &[1]);
        let mut reg = uv(1);
        reg.extend(uv(2));
        reg.extend(uv((2 << 1) | 1));
        reg.extend(uv(1));
        reg.extend(uv(1 << 1));
        reg.push(0);
        reg.extend(ccall);
        reg.extend(ret);
        let mut f = uv(1);
        f.push(0x10 | 0x40);
        f.extend(uv(0));
        f.extend(uv(2)); // prop 2
        f.extend(uv(2));
        f.extend(reg);
        f
    };
    let f_two = {
        let call_h = mk_mop(2, None, Some(5), &[], &[]);
        let add_op = mk_mop(3, None, None, &[1], &[0, 0]);
        let ret = mk_mop(5, None, None, &[], &[0, 1]);
        let mut reg = uv(1);
        reg.extend(uv(2));
        reg.extend(uv((3 << 1) | 1));
        reg.extend(uv(1));
        reg.extend(uv(1 << 1));
        reg.push(0);
        reg.extend(call_h);
        reg.extend(add_op);
        reg.extend(ret);
        let mut f = uv(1);
        f.push(0x10 | 0x40);
        f.extend(uv(0));
        f.extend(uv(3)); // prop 3
        f.extend(uv(2));
        f.extend(reg);
        f
    };
    let non_fn = mk_mop(5, None, None, &[], &[]);
    let mut mod_reg_v6 = uv(1);
    mod_reg_v6.extend(uv(0));
    mod_reg_v6.extend(uv(4 << 1));
    mod_reg_v6.extend(f_helper);
    mod_reg_v6.extend(f_main);
    mod_reg_v6.extend(f_two);
    mod_reg_v6.extend(non_fn);

    let mut root_v6 = uv(0);
    root_v6.push(0x01 | 0x10 | 0x40);
    root_v6.extend(uv(0));
    root_v6.extend(uv(5)); // dict 5
    root_v6.extend(uv(0)); // prop 0
    root_v6.extend(uv(2));
    root_v6.extend(mod_reg_v6);

    let v6_bytes = build_container(
        6,
        "StableHLO_v1",
        &dyn_strings,
        v6_dialects,
        &v6_attrs,
        &v6_types,
        &v6_props,
        &root_v6,
        true,
    );
    let decoded = decode_llvm_mlir_v6_to_text(&v6_bytes);
    assert!(decoded.is_some());
    let text = decoded.unwrap_or_default();
    assert!(text.contains("module @my_mod attributes {mhlo.num_partitions = 4 : i32, mhlo.num_replicas = 1 : i32, mhlo.sharding = \"{devices=[2,2]<=[4]}\"}"));
    assert!(text.contains("func.func private @helper() -> ()"));
    assert!(text.contains("func.func public @main(%arg0: tensor<4xf32>) -> tensor<4xf32>"));
    assert!(text.contains(
        "func.func public @two_out(%arg0: tensor<4xf32>) -> (tensor<4xf32>, tensor<4xf32>)"
    ));

    // Compile `f_main`-only v6 container end-to-end through `CompiledProgram::compile` (`compiler.rs` line 295)
    let mut single_mod_reg = uv(1);
    single_mod_reg.extend(uv(0));
    let simple_add_fn = {
        let add_op = mk_mop(3, None, None, &[1], &[0, 0]);
        let ret = mk_mop(5, None, None, &[], &[1]);
        let mut reg = uv(1);
        reg.extend(uv(2));
        reg.extend(uv((2 << 1) | 1));
        reg.extend(uv(1));
        reg.extend(uv(1 << 1));
        reg.push(0);
        reg.extend(add_op);
        reg.extend(ret);
        let mut f = uv(1);
        f.push(0x10 | 0x40);
        f.extend(uv(0));
        f.extend(uv(2));
        f.extend(uv(2));
        f.extend(reg);
        f
    };
    single_mod_reg.extend(uv(1 << 1));
    single_mod_reg.extend(simple_add_fn);
    let simple_root = [uv(0), vec![0x10], uv(0), uv(2), single_mod_reg].concat();
    let compilable_v6 = build_container(
        6,
        "LLVM_MLIR",
        &dyn_strings,
        v6_dialects,
        &v6_attrs,
        &v6_types,
        &v6_props,
        &simple_root,
        false,
    );
    let compiled = crate::compiler::CompiledProgram::compile("mlir", &compilable_v6, b"");
    assert!(compiled.is_ok());

    // Truncated section slices & truncated Section 8 properties
    for cut in 1..25 {
        if let Some(prefix) = compilable_v6.get(..cut) {
            let _ = decode_llvm_mlir_v6_to_text(prefix);
        }
    }
}

#[test]
#[allow(clippy::too_many_lines)]
fn test_llvm_v6_exhaustive_dense_mosaic_and_header_branches() {
    // 1. fmt_dense_elements across multi-element & 1-element f32, f64, i32, i64, index
    let dt_tables = V6Tables {
        types: vec![
            RawV6Type::Float("f32"),
            RawV6Type::Float("f64"),
            RawV6Type::Int(32, 1),
            RawV6Type::Int(64, 1),
            RawV6Type::Index,
            RawV6Type::Float("bf16"),
            RawV6Type::Tensor(vec![1], 0),
            RawV6Type::Tensor(vec![2], 1),
            RawV6Type::Tensor(vec![1], 1),
            RawV6Type::Tensor(vec![1], 2),
            RawV6Type::Tensor(vec![2], 3),
            RawV6Type::Tensor(vec![1], 3),
            RawV6Type::Tensor(vec![1], 4),
        ],
        attrs: vec![
            RawV6Attr::DenseElements(6, vec![0_u8; 8]), // 0: 2xf32 bytes on tensor<1xf32>
            RawV6Attr::DenseElements(7, vec![0_u8; 16]), // 1: 2xf64 on tensor<2xf64>
            RawV6Attr::DenseElements(8, vec![0_u8; 16]), // 2: 2xf64 on tensor<1xf64>
            RawV6Attr::DenseElements(8, vec![0_u8; 8]), // 3: 1xf64 on tensor<1xf64>
            RawV6Attr::DenseElements(9, vec![0_u8; 8]), // 4: 2xi32 on tensor<1xi32>
            RawV6Attr::DenseElements(10, vec![0_u8; 16]), // 5: 2xi64 on tensor<2xi64>
            RawV6Attr::DenseElements(11, vec![0_u8; 16]), // 6: 2xi64 on tensor<1xi64>
            RawV6Attr::DenseElements(11, vec![0_u8; 8]), // 7: 1xi64 on tensor<1xi64>
            RawV6Attr::DenseElements(12, vec![0_u8; 8]), // 8: 1xindex on tensor<1xindex>
            RawV6Attr::FloatBits(1, 1.5_f64.to_bits()), // 9: f64 FloatBits
            RawV6Attr::FloatBits(5, 0x3F80),            // 10: bf16 FloatBits
            RawV6Attr::FloatBits(0, 2.0_f32.to_bits().into()), // 11: f32 FloatBits
            RawV6Attr::Int(7),                          // 12: Int
            RawV6Attr::Opaque,                          // 13: Opaque
            RawV6Attr::Dict(vec![(0, 12)]),             // 14: Dict -> Int
            RawV6Attr::DenseElements(999, Vec::new()),  // 15: invalid DenseElements type idx
            RawV6Attr::Str(String::new()),              // 16: empty Str
            RawV6Attr::SymRef(String::from("dict_callee")), // 17: SymRef
            RawV6Attr::Dict(vec![(0, 13), (0, 16), (0, 17)]), // 18: Dict for func.call
            RawV6Attr::Str(String::from("{\"body\":\"QUJD\"}")), // 19: body JSON
            RawV6Attr::Dict(vec![(0, 13), (0, 19)]),    // 20: Dict with body JSON
            RawV6Attr::Str(String::from("direct_tgt")), // 21: target Str
            RawV6Attr::Str(String::from("{maximal=0}")), // 22: maximal sharding
            RawV6Attr::Str(String::from("{manual}")),   // 23: manual sharding
            RawV6Attr::Str(String::from("sdy.sharding")), // 24: sharding key
            RawV6Attr::Str(String::from("mesh_spec")),  // 25: custom sharding value
            RawV6Attr::Dict(vec![(0, 22)]),             // 26: Dict maximal
            RawV6Attr::Dict(vec![(0, 23)]),             // 27: Dict manual
            RawV6Attr::Dict(vec![(24, 25)]),            // 28: Dict key="sdy.sharding"
            RawV6Attr::Dict(vec![(0, 16)]),             // 29: Dict non-sharding
        ],
        props: vec![
            vec![9],
            vec![10],
            vec![11],
            vec![0],
            vec![15],
            vec![12],
            vec![13],
            vec![u64::MAX, 16], // 7: func.call invalid & empty prop -> dict fallback
            vec![0, (19 << 1) | 1, 21], // 8: custom_call shifted body + direct target
            vec![16, 20, 19 << 1], // 9: custom_call fallback loop (even, odd, '{', digits)
        ],
    };
    for ai in 0..=8 {
        assert!(dt_tables.fmt_dense_elements(ai).is_some());
    }

    // 2. format_mosaic_arith_constant & emit_mosaic_kernel_op all branches
    for pi in 0..=6 {
        let mop = V6OpNode {
            name: String::from("arith.constant"),
            dict_attr_idx: None,
            prop_idx: Some(pi),
            result_types: vec![6],
            operands: Vec::new(),
            regions: Vec::new(),
        };
        let _ = format_mosaic_arith_constant(&mop, &dt_tables);
    }
    for (di, rts) in [
        (Some(14), vec![4]),
        (Some(14), vec![2]),
        (Some(14), Vec::new()),
        (Some(13), Vec::new()),
    ] {
        let mop = V6OpNode {
            name: String::from("arith.constant"),
            dict_attr_idx: di,
            prop_idx: None,
            result_types: rts,
            operands: Vec::new(),
            regions: Vec::new(),
        };
        let _ = format_mosaic_arith_constant(&mop, &dt_tables);
    }
    let mut m_ssa = Vec::new();
    let mut stored = None;
    let mut tmp = 0_usize;
    let mut m_buf = String::new();
    for (mname, rts, ops_in) in [
        ("vector.load", vec![6], vec![99]),
        ("vector.load", vec![6], Vec::new()),
        ("vector.store", Vec::new(), Vec::new()),
        ("vector.broadcast", Vec::new(), Vec::new()),
        ("arith.subf", Vec::new(), Vec::new()),
        ("arith.mulf", Vec::new(), Vec::new()),
        ("arith.divf", Vec::new(), Vec::new()),
        ("tpu.matmul", Vec::new(), Vec::new()),
        ("tpu.unknown_op", vec![6], Vec::new()),
    ] {
        let mop = V6OpNode {
            name: String::from(mname),
            dict_attr_idx: None,
            prop_idx: None,
            result_types: rts,
            operands: ops_in,
            regions: Vec::new(),
        };
        emit_mosaic_kernel_op(
            &mop,
            &dt_tables,
            &mut m_ssa,
            &mut stored,
            "invalid_ty",
            "  ",
            &mut tmp,
            &mut m_buf,
        );
    }

    // 3. parse_ir_op with `mask & 0x08 != 0` and `ns == 0`, and emit_v6_ops for func.call / custom_call / empty-arg bb_header
    let succ0_op = [uv(0), vec![0x08], uv(0), uv(0)].concat();
    assert!(parse_ir_op(&succ0_op, 0, &[String::from("func.return")], 6).is_some());

    let extra_ops = vec![
        V6OpNode {
            name: String::from("func.call"),
            dict_attr_idx: Some(18),
            prop_idx: Some(7),
            result_types: vec![6],
            operands: Vec::new(),
            regions: Vec::new(),
        },
        V6OpNode {
            name: String::from("func.call"),
            dict_attr_idx: Some(13),
            prop_idx: None,
            result_types: vec![6],
            operands: Vec::new(),
            regions: Vec::new(),
        },
        V6OpNode {
            name: String::from("stablehlo.custom_call"),
            dict_attr_idx: Some(20),
            prop_idx: None,
            result_types: vec![6],
            operands: Vec::new(),
            regions: Vec::new(),
        },
        V6OpNode {
            name: String::from("stablehlo.custom_call"),
            dict_attr_idx: Some(26),
            prop_idx: Some(8),
            result_types: vec![6],
            operands: Vec::new(),
            regions: Vec::new(),
        },
        V6OpNode {
            name: String::from("stablehlo.custom_call"),
            dict_attr_idx: Some(27),
            prop_idx: Some(9),
            result_types: vec![6],
            operands: Vec::new(),
            regions: Vec::new(),
        },
        V6OpNode {
            name: String::from("stablehlo.custom_call"),
            dict_attr_idx: Some(28),
            prop_idx: None,
            result_types: vec![6],
            operands: Vec::new(),
            regions: Vec::new(),
        },
        V6OpNode {
            name: String::from("stablehlo.custom_call"),
            dict_attr_idx: Some(29),
            prop_idx: None,
            result_types: vec![6],
            operands: Vec::new(),
            regions: Vec::new(),
        },
        V6OpNode {
            name: String::from("stablehlo.custom_call"),
            dict_attr_idx: Some(13),
            prop_idx: None,
            result_types: vec![6],
            operands: Vec::new(),
            regions: Vec::new(),
        },
        V6OpNode {
            name: String::from("stablehlo.all_reduce"),
            dict_attr_idx: None,
            prop_idx: None,
            result_types: vec![6],
            operands: Vec::new(),
            regions: vec![V6Region {
                is_isolated: false,
                arg_types: Vec::new(),
                ops: Vec::new(),
            }],
        },
    ];
    let mut ssa_e = Vec::new();
    let mut e_out = String::new();
    emit_v6_ops(&extra_ops, &dt_tables, &mut ssa_e, &mut tmp, 2, &mut e_out);
    assert!(e_out.contains("@dict_callee"));
    assert!(e_out.contains("{maximal=0}"));
    assert!(e_out.contains("{manual}"));
    assert!(e_out.contains("mesh_spec"));

    // 4. Mosaic v0 containers with 0 args & without vector.store, plus v1/v6 header/alignment/visibility/sharding edge cases
    let mk_min_op = |id: u64, rts: &[u64], ops_in: &[u64]| -> Vec<u8> {
        let mut b = uv(id);
        let mut m = 0_u8;
        if !rts.is_empty() {
            m |= 0x02;
        }
        if !ops_in.is_empty() {
            m |= 0x04;
        }
        b.push(m);
        b.extend(uv(0));
        if !rts.is_empty() {
            b.extend(uv(rts.len() as u64));
            for &r in rts {
                b.extend(uv(r));
            }
        }
        if !ops_in.is_empty() {
            b.extend(uv(ops_in.len() as u64));
            for &o in ops_in {
                b.extend(uv(o));
            }
        }
        b
    };
    let m_strings = ["builtin", "func", "module", "func", "return"];
    let m_dials: &[DialectTestSpec<'_>] = &[
        ("builtin", None, &["module"]),
        ("func", None, &["func", "return"]),
    ];
    let m_tys = [(0, vec![2_u8])];
    // 0-arg Mosaic function -> returns None from `try_emit_mosaic_custom_call`
    let fn_0arg = {
        let ret = mk_min_op(2, &[], &[]);
        let reg = [uv(1), uv(0), uv(1 << 1), ret].concat();
        [uv(1), vec![0x10], uv(0), uv(2), reg].concat()
    };
    let mod_0arg = [
        uv(0),
        vec![0x10],
        uv(0),
        uv(2),
        uv(1),
        uv(0),
        uv(1 << 1),
        fn_0arg,
    ]
    .concat();
    let bc_0arg = build_container(
        0,
        "MLIR19",
        &m_strings,
        m_dials,
        &[],
        &m_tys,
        &[],
        &mod_0arg,
        false,
    );
    // 1-arg Mosaic function with NO `vector.store` -> hits `stored_out = None` with non-empty and empty `opnd_strs`
    let fn_nostore = {
        let ret = mk_min_op(2, &[], &[]);
        let reg = [uv(1), uv(1), uv((1 << 1) | 1), uv(1), uv(0), uv(0), ret].concat();
        [uv(1), vec![0x10], uv(0), uv(2), reg].concat()
    };
    let mod_nostore = [
        uv(0),
        vec![0x10],
        uv(0),
        uv(2),
        uv(1),
        uv(0),
        uv(1 << 1),
        fn_nostore,
    ]
    .concat();
    let bc_nostore = build_container(
        0,
        "MLIR20",
        &m_strings,
        m_dials,
        &[],
        &m_tys,
        &[],
        &mod_nostore,
        false,
    );

    let b64_enc = |raw: &[u8]| -> String {
        const TAB: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        let mut s = String::new();
        for ch in raw.chunks(3) {
            let b0 = ch.first().copied().unwrap_or(0);
            let b1 = ch.get(1).copied().unwrap_or(0);
            let b2 = ch.get(2).copied().unwrap_or(0);
            let n = (u32::from(b0) << 16) | (u32::from(b1) << 8) | u32::from(b2);
            s.push(TAB.get(((n >> 18) & 63) as usize).copied().unwrap_or(b'A') as char);
            s.push(TAB.get(((n >> 12) & 63) as usize).copied().unwrap_or(b'A') as char);
            s.push(if ch.len() > 1 {
                TAB.get(((n >> 6) & 63) as usize).copied().unwrap_or(b'A') as char
            } else {
                '='
            });
            s.push(if ch.len() > 2 {
                TAB.get((n & 63) as usize).copied().unwrap_or(b'A') as char
            } else {
                '='
            });
        }
        s
    };
    let cfg_0arg = format!("{{\"body\":\"{}\"}}", b64_enc(&bc_0arg));
    assert_eq!(
        try_emit_mosaic_custom_call(
            &cfg_0arg,
            &[],
            "",
            "tensor<4xf32>",
            "",
            &mut tmp,
            &mut m_buf
        ),
        None
    );
    let cfg_nostore = format!("{{\"body\":\"{}\"}}", b64_enc(&bc_nostore));
    assert_eq!(
        try_emit_mosaic_custom_call(
            &cfg_nostore,
            &[String::from("%in0")],
            "%r = ",
            "tensor<4xf32>",
            "",
            &mut tmp,
            &mut m_buf,
        ),
        Some(true)
    );
    assert_eq!(
        try_emit_mosaic_custom_call(
            &cfg_nostore,
            &[],
            "%r = ",
            "tensor<4xf32>",
            "",
            &mut tmp,
            &mut m_buf
        ),
        Some(true)
    );

    // `ver = 0` with `"LLVM"` producer & `allow_v0_mosaic = true` -> rejected (`None`), `ver = 1` container -> accepted by `parse_mlir_bytecode_container(..., true)`
    let bad_v0_llvm = build_container(
        0,
        "LLVM",
        &m_strings,
        m_dials,
        &[],
        &m_tys,
        &[],
        &mod_0arg,
        false,
    );
    assert!(parse_mlir_bytecode_container(&bad_v0_llvm, true).is_none());
    let v1_bc = build_container(
        1,
        "MLIR19",
        &m_strings,
        m_dials,
        &[],
        &m_tys,
        &[],
        &mod_0arg,
        false,
    );
    assert!(parse_mlir_bytecode_container(&v1_bc, true).is_some());

    // `decode_llvm_mlir_v6_to_text`: SymRefAttrIdx -> Str, align=1 header, even/empty root prop, non-func op in module, res_attrs manual/empty/non-Dict, shifted private vis, non-Func TypeRef, 0-region func
    let edge_strings = [
        "builtin",
        "func",
        "module",
        "func",
        "return",
        "",
        "private",
        "mhlo.sharding",
        "{manual}",
    ];
    let edge_dials: &[DialectTestSpec<'_>] = &[
        ("builtin", None, &["module"]),
        ("func", None, &["func", "return"]),
    ];
    let edge_attrs: &[AttrTestSpec] = &[
        (0, true, [uv(2), uv(5)].concat()), // 0: empty Str("")
        (0, true, [uv(6), uv(0)].concat()), // 1: TypeRef(0) where type 0 is Int (not Func)
        (0, true, [uv(2), uv(7)].concat()), // 2: Str("mhlo.sharding")
        (0, true, [uv(2), uv(8)].concat()), // 3: Str("{manual}")
        (0, true, [uv(4), uv(7)].concat()), // 4: SymRefAttrIdx(7) -> Str("private")
        (0, true, [uv(1), uv(2), uv(2), uv(0), uv(2), uv(3)].concat()), // 5: Dict {"mhlo.sharding": "", "mhlo.sharding": "{manual}"}
        (0, true, [uv(0), uv(2), uv(0), uv(5)].concat()), // 6: Array([0 (non-Dict), 5 (Dict)])
        (0, true, [uv(2), uv(6)].concat()), // 7: Str("private") (so `(7 << 1) | 1 == 15 >= 8` -> `direct = None`, `shifted = Some`)
    ];
    let edge_types = [(0, [uv(0), uv((32 << 2) | 1)].concat())];
    let edge_props = vec![
        vec![0],                                   // 0: even prop on root module (`(v & 1) == 0`)
        vec![0, 1, (6 << 1) | 1, 0, (7 << 1) | 1], // 1: func with non-Func TypeRef, odd shifted Array res_attrs >= attrs.len(), empty name, shifted "private"
        vec![0, 0, 6, 0, 0], // 2: func with non-TypeRef fn_ty, even Array res_attrs, non-private vis, 0 regions
    ];
    let non_fn_op = mk_min_op(2, &[], &[]);
    let fn_edge1 = [uv(1), vec![0x40], uv(0), uv(1)].concat();
    let fn_edge2 = [uv(1), vec![0x40], uv(0), uv(2)].concat();
    let mut edge_mod_reg = [uv(1), uv(0), uv(3 << 1)].concat();
    edge_mod_reg.extend(non_fn_op);
    edge_mod_reg.extend(fn_edge1);
    edge_mod_reg.extend(fn_edge2);
    let edge_root = [
        uv(0),
        vec![0x01 | 0x10 | 0x40],
        uv(0),
        uv(5),
        uv(0),
        uv(2),
        edge_mod_reg,
    ]
    .concat();
    let mut edge_v6 = build_container(
        6,
        "MLIR20",
        &edge_strings,
        edge_dials,
        edge_attrs,
        &edge_types,
        &edge_props,
        &edge_root,
        false,
    );
    // Append a dummy custom section 7 with `has_align = true` and `align = 1` (`align > 1` false branch)
    edge_v6.push(0x80 | 7);
    edge_v6.extend(uv(0));
    edge_v6.extend(uv(1));
    let edge_txt = decode_llvm_mlir_v6_to_text(&edge_v6).unwrap_or_default();
    assert!(edge_txt.contains("module @jax_module"));
    assert!(edge_txt.contains("func.func private @main() -> ()"));
    assert!(edge_txt.contains("func.func public @main() -> ()"));

    // 5. Remaining micro-branches: 0-byte f64/i64 DenseElements, custom_call no-body/digits/devices/no-dict,
    //    v6 is_iso without sub-section 4, align=3 & non-0xCB align=4, truncated s3 & s8, 0-region root, short fp, non-Str/non-sharding res_attrs
    let zero_dt = V6Tables {
        types: vec![
            RawV6Type::Float("f64"),
            RawV6Type::Int(64, 1),
            RawV6Type::Tensor(vec![2], 0),
            RawV6Type::Tensor(vec![2], 1),
        ],
        attrs: vec![
            RawV6Attr::DenseElements(2, Vec::new()),
            RawV6Attr::DenseElements(3, Vec::new()),
            RawV6Attr::Str(String::from("no_body_here")),
            RawV6Attr::Str(String::from("98765")),
            RawV6Attr::Str(String::from("{devices=[2,1]0,1}")),
            RawV6Attr::Dict(vec![(2, 4)]),
        ],
        props: vec![vec![7, 2, 99]],
    };
    assert_eq!(
        zero_dt.fmt_dense_elements(0).map(|x| x.0),
        Some(String::from("dense<0.0>"))
    );
    assert_eq!(
        zero_dt.fmt_dense_elements(1).map(|x| x.0),
        Some(String::from("dense<0>"))
    );
    let cc_ops = vec![
        V6OpNode {
            name: String::from("stablehlo.custom_call"),
            dict_attr_idx: None,
            prop_idx: Some(0),
            result_types: vec![2],
            operands: Vec::new(),
            regions: Vec::new(),
        },
        V6OpNode {
            name: String::from("stablehlo.custom_call"),
            dict_attr_idx: Some(5),
            prop_idx: None,
            result_types: vec![2],
            operands: Vec::new(),
            regions: Vec::new(),
        },
        V6OpNode {
            name: String::from("stablehlo.all_reduce"),
            dict_attr_idx: None,
            prop_idx: None,
            result_types: vec![2],
            operands: Vec::new(),
            regions: Vec::new(),
        },
        V6OpNode {
            name: String::from("stablehlo.reduce_scatter"),
            dict_attr_idx: None,
            prop_idx: None,
            result_types: vec![2],
            operands: Vec::new(),
            regions: Vec::new(),
        },
    ];
    emit_v6_ops(&cc_ops, &zero_dt, &mut ssa_e, &mut tmp, 2, &mut e_out);
    assert!(e_out.contains("{devices=[2,1]0,1}"));

    // v6 `is_iso = true` (`nri = 3`), `buf.get(pos) != Some(&4)` (`nb = 0` -> `uv(0) == [1] != 4`)
    let iso_no_sub4 = [uv(0), vec![0x10], uv(0), uv(3), uv(0)].concat();
    assert!(parse_ir_op(&iso_no_sub4, 0, &[String::from("builtin.module")], 6).is_some());

    // 0-region root module + odd shifted empty Str root prop + short `fp` + non-Str & non-sharding `res_attrs`, plus `align = 3` & non-0xCB `align = 4`
    let root_0reg = [uv(0), vec![0x40], uv(0), uv(0)].concat();
    let mut v6_0reg = build_container(
        6,
        "MLIR20",
        &edge_strings,
        edge_dials,
        edge_attrs,
        &edge_types,
        &[vec![1]], // `(1 >> 1) == 0` -> `edge_attrs[0] == Str("")` (`!s.is_empty()` is false)
        &root_0reg,
        false,
    );
    // Custom section 7 with `align = 3` (non-power-of-two) and custom section 7 with `align = 4` + non-0xCB byte
    v6_0reg.push(0x80 | 7);
    v6_0reg.extend(uv(0));
    v6_0reg.extend(uv(3));
    v6_0reg.push(0x80 | 7);
    v6_0reg.extend(uv(0));
    v6_0reg.extend(uv(4));
    while v6_0reg.len() % 4 == 0 {
        v6_0reg.extend([0x80 | 7, 1, 3]);
    }
    let _ = decode_llvm_mlir_v6_to_text(&v6_0reg);

    // Short `fp` (`len == 1`) & `res_attrs` Dict with non-Str value `(2, 1)` and non-sharding key `(1, 1)`
    let extra_edge_attrs: &[AttrTestSpec] = &[
        (0, true, [uv(2), uv(6)].concat()), // 0: Str("private") (non-sharding key)
        (0, true, [uv(6), uv(0)].concat()), // 1: TypeRef(0) (non-Str value)
        (0, true, [uv(1), uv(2), uv(0), uv(0), uv(0), uv(1)].concat()), // 2: Dict {("private", "private"), ("private", TypeRef(0))}
        (0, true, [uv(0), uv(1), uv(2)].concat()),                      // 3: Array([2])
    ];
    let short_fp_props = vec![vec![0], vec![0, 1, 3]];
    let fn_short1 = [uv(1), vec![0x40], uv(0), uv(0)].concat();
    let fn_short2 = [uv(1), vec![0x40], uv(0), uv(1)].concat();
    let short_mod_reg = [uv(1), uv(0), uv(2 << 1), fn_short1, fn_short2].concat();
    let short_root = [uv(0), vec![0x10], uv(0), uv(2), short_mod_reg].concat();
    let short_v6 = build_container(
        6,
        "MLIR20",
        &edge_strings,
        edge_dials,
        extra_edge_attrs,
        &edge_types,
        &short_fp_props,
        &short_root,
        false,
    );
    assert!(decode_llvm_mlir_v6_to_text(&short_v6).is_some());

    // Malformed Section 3 (fewer items than `n_attr + n_ty`) & malformed Section 8 (empty, truncated count, truncated plen)
    for bad_s8 in [Vec::new(), uv(2), [uv(1), uv(99)].concat()] {
        let mut raw_c = v6_0reg.clone();
        raw_c.push(8);
        raw_c.extend(uv(bad_s8.len() as u64));
        raw_c.extend(bad_s8);
        let _ = decode_llvm_mlir_v6_to_text(&raw_c);
    }
    let mut trunc_s3_c = MLIR_BYTECODE_MAGIC.to_vec();
    trunc_s3_c.extend(uv(6));
    trunc_s3_c.extend_from_slice(b"MLIR20\0");
    for (sid, spayload) in [
        (0_u8, vec![1_u8]),
        (1_u8, [uv(0), uv(0)].concat()),
        (2_u8, Vec::new()),
        (3_u8, [uv(2), uv(0)].concat()), // n_attr=2, n_ty=0, but s3 is empty afterwards!
        (4_u8, root_0reg),
    ] {
        trunc_s3_c.push(sid);
        trunc_s3_c.extend(uv(spayload.len() as u64));
        trunc_s3_c.extend(spayload);
    }
    assert!(decode_llvm_mlir_v6_to_text(&trunc_s3_c).is_none());
}
