//! Unit tests for `Threefry2x32` and `Philox4x32-10` PRNG subgraph fusion.

#![allow(clippy::too_many_lines, unused_imports)]

#[allow(clippy::wildcard_imports)]
use super::*;
use crate::compiler::CompiledProgram;
use crate::compiler::llo::BitwiseElementwiseFusionKernels;
use crate::compiler::llo::LloIr;
use crate::hal::{SimulatedTpuHal, TpuCoreVmState, TypedRegisterSlot};
use crate::proto::{HloComputationProto, HloInstructionProto, LiteralProto};
use crate::types::{MemoryLayout, Shape, TpuGeneration};
use std::fmt::Write as _;

/// Builds a clean-room rolled `stablehlo.while` Threefry `2x32` MLIR helper function body.
pub(super) fn rolled_threefry_split_4_mlir() -> &'static str {
    r#"
module @rolled_split {
  func.func public @main(%arg0: tensor<i32> {mhlo.layout_mode = "default"}) -> tensor<4x2xf32> {
%c32 = stablehlo.constant dense<32> : tensor<i32>
%hi_i = stablehlo.shift_right_logical %arg0, %c32 : tensor<i32>
%hi_u = stablehlo.convert %hi_i : (tensor<i32>) -> tensor<ui32>
%hi_1 = stablehlo.broadcast_in_dim %hi_u, dims = [] : (tensor<ui32>) -> tensor<1xui32>
%cmask_u = stablehlo.constant dense<4294967295> : tensor<ui32>
%cmask_i = stablehlo.convert %cmask_u : (tensor<ui32>) -> tensor<i32>
%lo_i = stablehlo.and %arg0, %cmask_i : tensor<i32>
%lo_u = stablehlo.convert %lo_i : (tensor<i32>) -> tensor<ui32>
%lo_1 = stablehlo.broadcast_in_dim %lo_u, dims = [] : (tensor<ui32>) -> tensor<1xui32>
%key = stablehlo.concatenate %hi_1, %lo_1, dim = 0 : (tensor<1xui32>, tensor<1xui32>) -> tensor<2xui32>
%iot = stablehlo.iota dim = 0 : tensor<8xui32>
%k0_1 = stablehlo.slice %key [0:1] : (tensor<2xui32>) -> tensor<1xui32>
%k0 = stablehlo.reshape %k0_1 : (tensor<1xui32>) -> tensor<ui32>
%k1_1 = stablehlo.slice %key [1:2] : (tensor<2xui32>) -> tensor<1xui32>
%k1 = stablehlo.reshape %k1_1 : (tensor<1xui32>) -> tensor<ui32>
%c0 = stablehlo.slice %iot [0:4] : (tensor<8xui32>) -> tensor<4xui32>
%c1 = stablehlo.slice %iot [4:8] : (tensor<8xui32>) -> tensor<4xui32>
%re = stablehlo.constant dense<[13, 15, 26, 6]> : tensor<4xui32>
%ro = stablehlo.constant dense<[17, 29, 16, 24]> : tensor<4xui32>
%kx = stablehlo.xor %k0, %k1 : tensor<ui32>
%cpar = stablehlo.constant dense<466688986> : tensor<ui32>
%ks2 = stablehlo.xor %kx, %cpar : tensor<ui32>
%bk0 = stablehlo.broadcast_in_dim %k0, dims = [] : (tensor<ui32>) -> tensor<4xui32>
%x0_0 = stablehlo.add %c0, %bk0 : tensor<4xui32>
%bk1 = stablehlo.broadcast_in_dim %k1, dims = [] : (tensor<ui32>) -> tensor<4xui32>
%x1_0 = stablehlo.add %c1, %bk1 : tensor<4xui32>
%cz0 = stablehlo.constant dense<0> : tensor<i32>
%cz1 = stablehlo.constant dense<0> : tensor<i32>
%w:9 = stablehlo.while(%it = %cz0, %st = %cz1, %wx0 = %x0_0, %wx1 = %x1_0, %wk1 = %k1, %wks2 = %ks2, %wk0 = %k0, %wre = %re, %wro = %ro) : tensor<i32>, tensor<i32>, tensor<4xui32>, tensor<4xui32>, tensor<ui32>, tensor<ui32>, tensor<ui32>, tensor<4xui32>, tensor<4xui32>
cond {
  %c5 = stablehlo.constant dense<5> : tensor<i32>
  %ok = stablehlo.compare LT, %it, %c5, SIGNED : (tensor<i32>, tensor<i32>) -> tensor<i1>
  stablehlo.return %ok : tensor<i1>
} do {
  %c1i = stablehlo.constant dense<1> : tensor<i32>
  %nit = stablehlo.add %it, %c1i : tensor<i32>
  %nst = stablehlo.add %st, %c1i : tensor<i32>
  %nx0 = stablehlo.add %wx0, %wx1 : tensor<4xui32>
  %nx1 = stablehlo.xor %nx0, %wx1 : tensor<4xui32>
  stablehlo.return %nit, %nst, %nx0, %nx1, %wks2, %wk0, %wk1, %wro, %wre : tensor<i32>, tensor<i32>, tensor<4xui32>, tensor<4xui32>, tensor<ui32>, tensor<ui32>, tensor<ui32>, tensor<4xui32>, tensor<4xui32>
}
%cat = stablehlo.concatenate %w#2, %w#3, dim = 0 : (tensor<4xui32>, tensor<4xui32>) -> tensor<8xui32>
%rsh = stablehlo.reshape %cat : (tensor<8xui32>) -> tensor<4x2xui32>
%out = stablehlo.convert %rsh : (tensor<4x2xui32>) -> tensor<4x2xf32>
return %out : tensor<4x2xf32>
  }
}
"#
}

/// Generates an unrolled 20-round Threefry `2x32` MLIR block producing `%cat : tensor<8xui32>` from `%k0 : tensor<ui32>`, `%k1 : tensor<ui32>`, `%c0 : tensor<4xui32>`,
///
/// `%c1 : tensor<4xui32>`.
///
/// # Arguments
///
/// * `prefix` - SSA identifier prefix.
pub(super) fn emit_unrolled_20round_body(prefix: &str) -> String {
    let mut s = String::new();
    let _ = write!(
        s,
        "    %{prefix}_kx = stablehlo.xor %{prefix}_k0, %{prefix}_k1 : tensor<ui32>\n\
         \x20   %{prefix}_par = stablehlo.constant dense<466688986> : tensor<ui32>\n\
         \x20   %{prefix}_ks2 = stablehlo.xor %{prefix}_kx, %{prefix}_par : tensor<ui32>\n\
         \x20   %{prefix}_bk0_0 = stablehlo.broadcast_in_dim %{prefix}_k0, dims = [] : (tensor<ui32>) -> tensor<4xui32>\n\
         \x20   %{prefix}_x0_0 = stablehlo.add %{prefix}_c0, %{prefix}_bk0_0 : tensor<4xui32>\n\
         \x20   %{prefix}_bk1_0 = stablehlo.broadcast_in_dim %{prefix}_k1, dims = [] : (tensor<ui32>) -> tensor<4xui32>\n\
         \x20   %{prefix}_x1_0 = stablehlo.add %{prefix}_c1, %{prefix}_bk1_0 : tensor<4xui32>\n"
    );
    let mut x0 = format!("%{prefix}_x0_0");
    let mut x1 = format!("%{prefix}_x1_0");
    let keys = [
        format!("%{prefix}_k0"),
        format!("%{prefix}_k1"),
        format!("%{prefix}_ks2"),
    ];
    for r in 0..20_usize {
        let rot = THREEFRY2X32_ROTATIONS.get(r & 7).copied().unwrap_or(13);
        let right_shift = 32 - rot;
        let ax0 = format!("%{prefix}_ax0_{r}");
        let ax1 = format!("%{prefix}_ax1_{r}");
        let _ = write!(
            s,
            "    {ax0} = stablehlo.add {x0}, {x1} : tensor<4xui32>\n\
             \x20   %{prefix}_sl_c_{r} = stablehlo.constant dense<{rot}> : tensor<ui32>\n\
             \x20   %{prefix}_sl_b_{r} = stablehlo.broadcast_in_dim %{prefix}_sl_c_{r}, dims = [] : (tensor<ui32>) -> tensor<4xui32>\n\
             \x20   %{prefix}_sl_{r} = stablehlo.shift_left {x1}, %{prefix}_sl_b_{r} : tensor<4xui32>\n\
             \x20   %{prefix}_sr_c_{r} = stablehlo.constant dense<{right_shift}> : tensor<ui32>\n\
             \x20   %{prefix}_sr_b_{r} = stablehlo.broadcast_in_dim %{prefix}_sr_c_{r}, dims = [] : (tensor<ui32>) -> tensor<4xui32>\n\
             \x20   %{prefix}_sr_{r} = stablehlo.shift_right_logical {x1}, %{prefix}_sr_b_{r} : tensor<4xui32>\n\
             \x20   %{prefix}_or_{r} = stablehlo.or %{prefix}_sl_{r}, %{prefix}_sr_{r} : tensor<4xui32>\n\
             \x20   {ax1} = stablehlo.xor {ax0}, %{prefix}_or_{r} : tensor<4xui32>\n"
        );
        x0 = ax0;
        x1 = ax1;
        if (r + 1) % 4 == 0 {
            let inj = (r + 1) / 4;
            let ka = keys.get(inj % 3).cloned().unwrap_or_default();
            let kb = keys.get((inj + 1) % 3).cloned().unwrap_or_default();
            let nx0 = format!("%{prefix}_ix0_{inj}");
            let nx1 = format!("%{prefix}_ix1_{inj}");
            let _ = write!(
                s,
                "    %{prefix}_bka_{inj} = stablehlo.broadcast_in_dim {ka}, dims = [] : (tensor<ui32>) -> tensor<4xui32>\n\
                 \x20   {nx0} = stablehlo.add {x0}, %{prefix}_bka_{inj} : tensor<4xui32>\n\
                 \x20   %{prefix}_bkb_{inj} = stablehlo.broadcast_in_dim {kb}, dims = [] : (tensor<ui32>) -> tensor<4xui32>\n\
                 \x20   %{prefix}_t1_{inj} = stablehlo.add {x1}, %{prefix}_bkb_{inj} : tensor<4xui32>\n\
                 \x20   %{prefix}_ci_{inj} = stablehlo.constant dense<{inj}> : tensor<ui32>\n\
                 \x20   %{prefix}_bi_{inj} = stablehlo.broadcast_in_dim %{prefix}_ci_{inj}, dims = [] : (tensor<ui32>) -> tensor<4xui32>\n\
                 \x20   {nx1} = stablehlo.add %{prefix}_t1_{inj}, %{prefix}_bi_{inj} : tensor<4xui32>\n"
            );
            x0 = nx0;
            x1 = nx1;
        }
    }
    let _ = writeln!(
        s,
        "    %{prefix}_cat = stablehlo.concatenate {x0}, {x1}, dim = 0 : (tensor<4xui32>, tensor<4xui32>) -> tensor<8xui32>"
    );
    s
}

/// Creates a test [`Shape`] with element type `et` and dimensions `dims`.
///
/// # Arguments
///
/// * `et` - Tensor [`ElementType`].
/// * `dims` - Tensor dimension extents.
pub(super) fn mk_test_shape(et: ElementType, dims: &[i64]) -> Shape {
    Shape {
        element_type: et,
        dims: dims.to_vec(),
        dynamic_dims: vec![false; dims.len()],
        layout: MemoryLayout::default_tpu_tiled(dims.len()),
    }
}

/// Creates a minimal [`TpuInstructionBundle`] with `opcode`, `ops`, `out`, and optional `output_shape`.
///
/// # Arguments
///
/// * `opcode` - Bundle [`TpuOpCode`].
/// * `ops` - Input register slot indices.
/// * `out` - Destination register slot index.
/// * `output_shape` - Optional output [`Shape`].
pub(super) fn mk_test_bundle(
    opcode: TpuOpCode,
    ops: Vec<usize>,
    out: usize,
    output_shape: Option<Shape>,
) -> TpuInstructionBundle {
    TpuInstructionBundle {
        pc_offset: 0,
        opcode,
        operand_slots: ops,
        output_slot: out,
        sync_flag_id: 0,
        attrs: InstructionAttrs {
            output_shape,
            ..InstructionAttrs::default()
        },
    }
}

/// Creates a scalar `u32` [`TpuOpCode::Constant`] bundle at `out`.
///
/// # Arguments
///
/// * `val` - Scalar 32-bit unsigned constant.
/// * `out` - Destination register slot index.
pub(super) fn mk_u32_const(val: u32, out: usize) -> TpuInstructionBundle {
    let mut b = mk_test_bundle(
        TpuOpCode::Constant,
        Vec::new(),
        out,
        Some(mk_test_shape(ElementType::U32, &[])),
    );
    b.attrs.constant_bytes = val.to_le_bytes().to_vec();
    b
}

/// Creates a vector `u32` [`TpuOpCode::Constant`] bundle at `out`.
///
/// # Arguments
///
/// * `vals` - Vector 32-bit unsigned constants.
/// * `out` - Destination register slot index.
pub(super) fn mk_u32_vec_const(vals: &[u32], out: usize) -> TpuInstructionBundle {
    let mut b = mk_test_bundle(
        TpuOpCode::Constant,
        Vec::new(),
        out,
        Some(mk_test_shape(
            ElementType::U32,
            &[i64::try_from(vals.len()).unwrap_or(0)],
        )),
    );
    b.attrs.constant_bytes = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    b
}

/// Allocates and increments `*next_slot`.
///
/// # Arguments
///
/// * `next_slot` - Monotonic register slot counter.
pub(super) fn alloc_slot(next_slot: &mut usize) -> usize {
    let s = *next_slot;
    *next_slot = next_slot.saturating_add(1);
    s
}

/// Appends a synthetic rolled 5-iteration `While` Threefry core to `bundles` and returns its planar `Concatenate` output slot.
///
/// # Arguments
///
/// * `bundles` - Target instruction bundle list.
/// * `next_slot` - Monotonic register slot counter.
/// * `k0_slot` - Key word 0 register slot.
/// * `k1_slot` - Key word 1 register slot.
/// * `c0_slot` - Counter word 0 register slot.
/// * `c1_slot` - Counter word 1 register slot.
/// * `out_elems` - Output element count.
#[allow(clippy::too_many_arguments)]
pub(super) fn push_rolled_threefry_core(
    bundles: &mut Vec<TpuInstructionBundle>,
    next_slot: &mut usize,
    k0_slot: usize,
    k1_slot: usize,
    c0_slot: usize,
    c1_slot: usize,
    out_elems: i64,
) -> usize {
    let z_slot = alloc_slot(next_slot);
    bundles.push(mk_u32_const(0, z_slot));
    let rot_even_slot = alloc_slot(next_slot);
    bundles.push(mk_u32_vec_const(&THREEFRY_ROT_EVEN, rot_even_slot));
    let rot_odd_slot = alloc_slot(next_slot);
    bundles.push(mk_u32_vec_const(&THREEFRY_ROT_ODD, rot_odd_slot));
    let par_slot = alloc_slot(next_slot);
    bundles.push(mk_u32_const(THREEFRY2X32_PARITY, par_slot));
    let key_xor_slot = alloc_slot(next_slot);
    bundles.push(mk_test_bundle(
        TpuOpCode::XorBytes,
        vec![k0_slot, k1_slot],
        key_xor_slot,
        None,
    ));
    let ks2_slot = alloc_slot(next_slot);
    bundles.push(mk_test_bundle(
        TpuOpCode::XorBytes,
        vec![key_xor_slot, par_slot],
        ks2_slot,
        None,
    ));
    let x0_slot = alloc_slot(next_slot);
    bundles.push(mk_test_bundle(
        TpuOpCode::AddS32,
        vec![c0_slot, k0_slot],
        x0_slot,
        None,
    ));
    let x1_slot = alloc_slot(next_slot);
    bundles.push(mk_test_bundle(
        TpuOpCode::AddS32,
        vec![k1_slot, c1_slot],
        x1_slot,
        None,
    ));

    let st_base = *next_slot;
    *next_slot = next_slot.saturating_add(9);
    let state_slots: Vec<usize> = (st_base..(st_base + 9)).collect();
    let y0_state = state_slots.get(2).copied().unwrap_or(0);
    let y1_state = state_slots.get(3).copied().unwrap_or(0);
    let c5_slot = alloc_slot(next_slot);
    let lt_slot = alloc_slot(next_slot);
    let mut w = mk_test_bundle(
        TpuOpCode::While,
        vec![
            z_slot,
            z_slot,
            x0_slot,
            x1_slot,
            k1_slot,
            ks2_slot,
            k0_slot,
            rot_even_slot,
            rot_odd_slot,
        ],
        st_base,
        None,
    );
    w.attrs.while_state_slots = state_slots;
    w.attrs.sub_computations = vec![vec![
        mk_u32_const(5, c5_slot),
        mk_test_bundle(TpuOpCode::CompareLt, vec![z_slot, c5_slot], lt_slot, None),
    ]];
    bundles.push(w);

    let cat_slot = alloc_slot(next_slot);
    bundles.push(mk_test_bundle(
        TpuOpCode::Concatenate,
        vec![y0_state, y1_state],
        cat_slot,
        Some(mk_test_shape(ElementType::U32, &[out_elems])),
    ));
    cat_slot
}

/// Unit tests for AST, `HloModuleProto`, and `randint`/`uniform`/`normal` bundle fusion.
///
mod ast_hlo_distribution_tests;
/// Unit tests for internal PRNG matcher guards, planar consumers, and split branches.
///
mod defensive_matcher_branch_tests;
/// Unit tests for rolled/unrolled `Threefry2x32` JAX parity and `Philox4x32-10` kernels.
///
mod threefry_philox_parity_tests;
