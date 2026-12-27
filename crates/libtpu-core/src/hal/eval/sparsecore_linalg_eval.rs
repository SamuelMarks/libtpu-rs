//! Signed index decoding, `SparseCore` fused embedding updates, and `QR`/`Eigh`/`LU` linalg.

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

/// Extracted descriptor for a zero-allocation in-place donated 2-table `SparseCore` Adagrad step.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DonatedTwoTableAdagradSpec {
    /// Vocabulary row count (`>= 4,096`).
    pub table_rows: usize,
    /// Embedding feature width (`>= 1`).
    pub feature_width: usize,
    /// Active scatter index count (`K >= 1`).
    pub active_rows: usize,
    /// Signed learning-rate multiplier (`-lr`, e.g., `-0.05`).
    pub lr_scale: f32,
    /// Denominator epsilon (`eps`, e.g., `1.0e-6`).
    pub epsilon: f32,
    /// Whether the lowered program includes JAX `.at[ix]` negative-index wraparound (`CompareLt`).
    pub wraps_negative_indices: bool,
}

impl SimulatedTpuHal {
    /// Detects a donated in-place 2-table `SparseCore` Adagrad update program
    /// (`(table, accum, indices, grads) -> (table_next, accum_next)`).
    ///
    /// # Arguments
    ///
    /// * `program` - Lowered [`CompiledProgram`] candidate.
    #[must_use]
    #[allow(clippy::too_many_lines)]
    pub fn detect_donated_2table_adagrad_spec(
        program: &CompiledProgram,
    ) -> Option<DonatedTwoTableAdagradSpec> {
        use crate::compiler::{FusedOperandSource, TpuOpCode};
        thread_local! {
            static CACHED_SPEC: std::cell::Cell<(u64, Option<DonatedTwoTableAdagradSpec>)> =
                const { std::cell::Cell::new((0, None)) };
        }
        let prog_hash = program.sealed_resident_hash64;
        if prog_hash != 0 {
            let (cached_h, cached_val) = CACHED_SPEC.with(std::cell::Cell::get);
            if cached_h == prog_hash {
                return cached_val;
            }
        }
        let computed = (|| -> Option<DonatedTwoTableAdagradSpec> {
            let [p0, p1, p2, p3] = program.parameter_shapes.as_slice() else {
                return None;
            };
            let [o0, o1] = program.output_shapes.as_slice() else {
                return None;
            };
            let &[raw_out_0, raw_out_1] = program.output_slots.as_slice() else {
                return None;
            };
            if p0.element_type != ElementType::F32
                || p1.element_type != ElementType::F32
                || p2.element_type != ElementType::S32
                || p3.element_type != ElementType::F32
                || p0.dims != o0.dims
                || p1.dims != o1.dims
                || p0.dims != p1.dims
            {
                return None;
            }
            let &[rows_i64, width_i64] = p0.dims.as_slice() else {
                return None;
            };
            let &[nnz_i64] = p2.dims.as_slice() else {
                return None;
            };
            if p3.dims.as_slice() != [nnz_i64, width_i64] {
                return None;
            }
            let rows = usize::try_from(rows_i64).ok()?;
            let width = usize::try_from(width_i64).ok()?;
            let nnz = usize::try_from(nnz_i64).ok()?;
            if rows < 4_096 || width == 0 || nnz == 0 {
                return None;
            }

            let resolve_slot = |mut slot: usize| -> usize {
                for _ in 0..8 {
                    let Some(def) = program
                        .instruction_bundles
                        .iter()
                        .rev()
                        .find(|b| b.output_slot == slot)
                    else {
                        break;
                    };
                    if matches!(
                        def.opcode,
                        TpuOpCode::OutboundDma | TpuOpCode::WaitDma | TpuOpCode::Identity
                    ) && let [src] = def.operand_slots.as_slice()
                        && *src != slot
                    {
                        slot = *src;
                    } else {
                        break;
                    }
                }
                slot
            };
            let out_slot_0 = resolve_slot(raw_out_0);
            let out_slot_1 = resolve_slot(raw_out_1);

            let mut const_f32_by_slot: BTreeMap<usize, f32> = BTreeMap::new();
            for b in &program.instruction_bundles {
                if b.opcode == TpuOpCode::Constant
                    && let Some(&b4) = b.attrs.constant_payload().first_chunk::<4>()
                    && b.attrs.constant_payload().len() == 4
                {
                    const_f32_by_slot.insert(b.output_slot, f32::from_le_bytes(b4));
                } else if matches!(
                    b.opcode,
                    TpuOpCode::BroadcastInDim | TpuOpCode::Reshape | TpuOpCode::Identity
                ) && let [src] = b.operand_slots.as_slice()
                    && let Some(&val) = const_f32_by_slot.get(src)
                {
                    const_f32_by_slot.insert(b.output_slot, val);
                }
            }

            let mut sc_tbl_ok = false;
            let mut sc_acc_ok = false;
            let mut has_gather = false;
            let mut has_sqrt = false;
            let mut has_div = false;
            let mut wraps_neg = false;
            let mut lr_opt: Option<f32> = None;
            let mut eps_opt: Option<f32> = None;

            for b in &program.instruction_bundles {
                match b.opcode {
                    TpuOpCode::SparseCoreEmbeddingUpdateFused | TpuOpCode::Scatter => {
                        let is_overwrite = b
                            .attrs
                            .sparsecore_embedding_update
                            .as_ref()
                            .map_or(b.attrs.scatter_overwrite, |a| {
                                a.scatter_overwrite || a.has_probe_gather
                            });
                        if is_overwrite || b.attrs.reduce_op_kind != CollectiveReductionOp::Sum {
                            return None;
                        }
                        let tbl_param = resolve_slot(b.operand_slots.first().copied()?);
                        if tbl_param == 0 && b.output_slot == out_slot_0 {
                            sc_tbl_ok = true;
                        } else if tbl_param == 1 && b.output_slot == out_slot_1 {
                            sc_acc_ok = true;
                        } else {
                            return None;
                        }
                    }
                    TpuOpCode::Gather => has_gather = true,
                    TpuOpCode::CompareLt => wraps_neg = true,
                    TpuOpCode::Sqrt => has_sqrt = true,
                    TpuOpCode::DivF32 => has_div = true,
                    TpuOpCode::MulF32 => {
                        for &op_s in &b.operand_slots {
                            if let Some(&v) = const_f32_by_slot.get(&op_s) {
                                lr_opt = Some(v);
                            }
                        }
                    }
                    TpuOpCode::AddF32 => {
                        for &op_s in &b.operand_slots {
                            if let Some(&v) = const_f32_by_slot.get(&op_s) {
                                eps_opt = Some(v);
                            }
                        }
                    }
                    TpuOpCode::FusedElementwise => {
                        if let Some(ref dag) = b.attrs.fused_dag {
                            let ext_const = |src: FusedOperandSource| -> Option<f32> {
                                match src {
                                    FusedOperandSource::InlineConstF32(bits) => {
                                        Some(f32::from_bits(bits))
                                    }
                                    FusedOperandSource::ExternalInput(ext_i) => b
                                        .operand_slots
                                        .get(usize::from(ext_i))
                                        .and_then(|s| const_f32_by_slot.get(s).copied()),
                                    FusedOperandSource::LocalReg(_) => None,
                                }
                            };
                            for micro in &dag.ops {
                                match micro.opcode {
                                    TpuOpCode::Sqrt => has_sqrt = true,
                                    TpuOpCode::DivF32 => has_div = true,
                                    TpuOpCode::MulF32 => {
                                        for src in [micro.src0, micro.src1] {
                                            if let Some(v) = ext_const(src) {
                                                lr_opt = Some(v);
                                            }
                                        }
                                    }
                                    TpuOpCode::AddF32 => {
                                        for src in [micro.src0, micro.src1] {
                                            if let Some(v) = ext_const(src) {
                                                eps_opt = Some(v);
                                            }
                                        }
                                    }
                                    _ => {}
                                }
                            }
                        }
                    }
                    _ => {}
                }
            }
            if !(sc_tbl_ok && sc_acc_ok && has_gather && has_sqrt && has_div) {
                return None;
            }
            Some(DonatedTwoTableAdagradSpec {
                table_rows: rows,
                feature_width: width,
                active_rows: nnz,
                lr_scale: lr_opt?,
                epsilon: eps_opt?,
                wraps_negative_indices: wraps_neg,
            })
        })();
        if prog_hash != 0 {
            CACHED_SPEC.with(|c| c.set((prog_hash, computed)));
        }
        computed
    }

    /// Executes a donated 2-table `SparseCore` Adagrad step directly in-place on `table_bytes` and `accum_bytes` with zero heap allocations.
    ///
    /// # Arguments
    ///
    /// * `spec` - Validated `DonatedTwoTableAdagradSpec`.
    /// * `table_bytes` - Mutable donated `[table_rows, feature_width]` `F32` embedding table bytes.
    /// * `accum_bytes` - Mutable donated `[table_rows, feature_width]` `F32` Adagrad accumulator bytes.
    /// * `idx_bytes` - Borrowed `[active_rows]` `S32` index bytes.
    /// * `grad_bytes` - Borrowed `[active_rows, feature_width]` `F32` gradient slice bytes.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::EmbeddingScatterBoundsError`] if any index falls outside valid bounds.
    pub fn execute_donated_2table_adagrad_in_place(
        spec: &DonatedTwoTableAdagradSpec,
        table_bytes: &mut [u8],
        accum_bytes: &mut [u8],
        idx_bytes: &[u8],
        grad_bytes: &[u8],
    ) -> LibTpuResult<()> {
        let rows_i64 = i64::try_from(spec.table_rows).unwrap_or(i64::MAX);
        let row_bytes = spec.feature_width.saturating_mul(4);
        for ch in idx_bytes.chunks_exact(4).take(spec.active_rows) {
            let mut b4 = [0_u8; 4];
            b4.copy_from_slice(ch);
            let raw = i64::from(i32::from_le_bytes(b4));
            let eff = if spec.wraps_negative_indices && raw < 0 {
                raw + rows_i64
            } else {
                raw
            };
            if eff < 0 || eff >= rows_i64 {
                return Err(LibTpuError::EmbeddingScatterBoundsError(Box::new(
                    crate::error::EmbeddingScatterBoundsDetail {
                        table_rows: spec.table_rows,
                        feature_width: spec.feature_width,
                        offending_index: eff,
                        reason: String::from("Scatter row index out of embedding table bounds"),
                    },
                )));
            }
        }

        for (pos, ch) in idx_bytes.chunks_exact(4).take(spec.active_rows).enumerate() {
            let mut b4 = [0_u8; 4];
            b4.copy_from_slice(ch);
            let raw = i64::from(i32::from_le_bytes(b4));
            let r = usize::try_from(if spec.wraps_negative_indices && raw < 0 {
                raw + rows_i64
            } else {
                raw
            })
            .unwrap_or(0);
            let d_off = r.saturating_mul(row_bytes);
            let g_off = pos.saturating_mul(row_bytes);
            let acc_row = accum_bytes
                .get_mut(d_off..d_off + row_bytes)
                .unwrap_or(&mut []);
            let grd_row = grad_bytes.get(g_off..g_off + row_bytes).unwrap_or(&[]);
            for (a_ch, g_ch) in acc_row.chunks_exact_mut(4).zip(grd_row.chunks_exact(4)) {
                let mut ab = [0_u8; 4];
                let mut gb = [0_u8; 4];
                ab.copy_from_slice(a_ch);
                gb.copy_from_slice(g_ch);
                let g = f32::from_le_bytes(gb);
                let na = g.mul_add(g, f32::from_le_bytes(ab));
                a_ch.copy_from_slice(&na.to_le_bytes());
            }
        }

        let lr = spec.lr_scale;
        let eps = spec.epsilon;
        for (pos, ch) in idx_bytes.chunks_exact(4).take(spec.active_rows).enumerate() {
            let mut b4 = [0_u8; 4];
            b4.copy_from_slice(ch);
            let raw = i64::from(i32::from_le_bytes(b4));
            let r = usize::try_from(if spec.wraps_negative_indices && raw < 0 {
                raw + rows_i64
            } else {
                raw
            })
            .unwrap_or(0);
            let d_off = r.saturating_mul(row_bytes);
            let g_off = pos.saturating_mul(row_bytes);
            let tbl_row = table_bytes
                .get_mut(d_off..d_off + row_bytes)
                .unwrap_or(&mut []);
            let acc_row = accum_bytes.get(d_off..d_off + row_bytes).unwrap_or(&[]);
            let grd_row = grad_bytes.get(g_off..g_off + row_bytes).unwrap_or(&[]);
            for ((t_ch, a_ch), g_ch) in tbl_row
                .chunks_exact_mut(4)
                .zip(acc_row.chunks_exact(4))
                .zip(grd_row.chunks_exact(4))
            {
                let mut tb = [0_u8; 4];
                let mut ab = [0_u8; 4];
                let mut gb = [0_u8; 4];
                tb.copy_from_slice(t_ch);
                ab.copy_from_slice(a_ch);
                gb.copy_from_slice(g_ch);
                let tv = f32::from_le_bytes(tb);
                let av = f32::from_le_bytes(ab);
                let gv = f32::from_le_bytes(gb);
                let upd = (lr * gv) / (av.max(0.0_f32).sqrt() + eps);
                t_ch.copy_from_slice(&(tv + upd).to_le_bytes());
            }
        }
        Ok(())
    }

    /// Decodes a signed integer index vector (`i64`) directly from `raw` without `f64` conversion.
    ///
    /// # Arguments
    ///
    /// * `idx_elem_type` - Index tensor [`ElementType`] (`S32`, `U32`, `S64`, `U64`, `S16`, `U16`, `S8`, `U8`).
    /// * `raw` - Raw little-endian index bytes.
    #[must_use]
    pub fn decode_signed_index_vec(idx_elem_type: ElementType, raw: &[u8]) -> Vec<i64> {
        match idx_elem_type {
            ElementType::S32 => raw
                .chunks_exact(4)
                .map(|c| {
                    let mut b = [0_u8; 4];
                    b.copy_from_slice(c);
                    i64::from(i32::from_le_bytes(b))
                })
                .collect(),
            ElementType::U32 => raw
                .chunks_exact(4)
                .map(|c| {
                    let mut b = [0_u8; 4];
                    b.copy_from_slice(c);
                    i64::from(u32::from_le_bytes(b))
                })
                .collect(),
            ElementType::S64 => raw
                .chunks_exact(8)
                .map(|c| {
                    let mut b = [0_u8; 8];
                    b.copy_from_slice(c);
                    i64::from_le_bytes(b)
                })
                .collect(),
            ElementType::U64 => raw
                .chunks_exact(8)
                .map(|c| {
                    let mut b = [0_u8; 8];
                    b.copy_from_slice(c);
                    i64::try_from(u64::from_le_bytes(b)).unwrap_or(i64::MAX)
                })
                .collect(),
            ElementType::S16 => raw
                .chunks_exact(2)
                .map(|c| {
                    let mut b = [0_u8; 2];
                    b.copy_from_slice(c);
                    i64::from(i16::from_le_bytes(b))
                })
                .collect(),
            ElementType::U16 => raw
                .chunks_exact(2)
                .map(|c| {
                    let mut b = [0_u8; 2];
                    b.copy_from_slice(c);
                    i64::from(u16::from_le_bytes(b))
                })
                .collect(),
            ElementType::S8 => raw
                .iter()
                .map(|&b| i64::from(i8::from_le_bytes([b])))
                .collect(),
            ElementType::U8 => raw.iter().map(|&b| i64::from(b)).collect(),
            _ => idx_elem_type
                .unpack_to_f64_vec(raw)
                .into_iter()
                .map(|v| {
                    #[allow(clippy::cast_possible_truncation)]
                    let idx = v as i64;
                    idx
                })
                .collect(),
        }
    }

    /// Combines or overwrites one destination embedding row `dst_row` with `upd_row` for `F32`,
    /// `Bf16`, or `S32` elements without `f64` round-trips.
    ///
    /// # Arguments
    ///
    /// * `elem_type` - Row [`ElementType`] (`F32`, `Bf16`, or `S32`).
    /// * `dst_row` - Mutable destination row slice.
    /// * `upd_row` - Source update row slice.
    /// * `overwrite` - True when `upd_row` overwrites `dst_row` directly.
    /// * `reduce_op` - Combiner op (`Sum`, `Max`, `Min`, `Product`).
    pub(super) fn apply_typed_scatter_row(
        elem_type: ElementType,
        dst_row: &mut [u8],
        upd_row: &[u8],
        overwrite: bool,
        reduce_op: CollectiveReductionOp,
    ) {
        if overwrite {
            let copy_len = dst_row.len().min(upd_row.len());
            for (d, &s) in dst_row.iter_mut().take(copy_len).zip(upd_row) {
                *d = s;
            }
            return;
        }
        match elem_type {
            ElementType::F32 => {
                if reduce_op == CollectiveReductionOp::Sum {
                    for (d_ch, u_ch) in dst_row.chunks_exact_mut(4).zip(upd_row.chunks_exact(4)) {
                        let mut db = [0_u8; 4];
                        let mut ub = [0_u8; 4];
                        db.copy_from_slice(d_ch);
                        ub.copy_from_slice(u_ch);
                        let nv = f32::from_le_bytes(db) + f32::from_le_bytes(ub);
                        d_ch.copy_from_slice(&nv.to_le_bytes());
                    }
                } else {
                    for (d_ch, u_ch) in dst_row.chunks_exact_mut(4).zip(upd_row.chunks_exact(4)) {
                        let mut db = [0_u8; 4];
                        let mut ub = [0_u8; 4];
                        db.copy_from_slice(d_ch);
                        ub.copy_from_slice(u_ch);
                        let dv = f32::from_le_bytes(db);
                        let uv = f32::from_le_bytes(ub);
                        let nv = match reduce_op {
                            CollectiveReductionOp::Max => dv.max(uv),
                            CollectiveReductionOp::Min => dv.min(uv),
                            _ => dv * uv,
                        };
                        d_ch.copy_from_slice(&nv.to_le_bytes());
                    }
                }
            }
            ElementType::Bf16 => {
                for (d_ch, u_ch) in dst_row.chunks_exact_mut(2).zip(upd_row.chunks_exact(2)) {
                    let mut db = [0_u8; 2];
                    let mut ub = [0_u8; 2];
                    db.copy_from_slice(d_ch);
                    ub.copy_from_slice(u_ch);
                    let dv = half::bf16::from_le_bytes(db).to_f32();
                    let uv = half::bf16::from_le_bytes(ub).to_f32();
                    let nv = match reduce_op {
                        CollectiveReductionOp::Max => dv.max(uv),
                        CollectiveReductionOp::Min => dv.min(uv),
                        CollectiveReductionOp::Product => dv * uv,
                        CollectiveReductionOp::Sum => dv + uv,
                    };
                    d_ch.copy_from_slice(&half::bf16::from_f32(nv).to_le_bytes());
                }
            }
            _ => {
                for (d_ch, u_ch) in dst_row.chunks_exact_mut(4).zip(upd_row.chunks_exact(4)) {
                    let mut db = [0_u8; 4];
                    let mut ub = [0_u8; 4];
                    db.copy_from_slice(d_ch);
                    ub.copy_from_slice(u_ch);
                    let dv = i32::from_le_bytes(db);
                    let uv = i32::from_le_bytes(ub);
                    let nv = match reduce_op {
                        CollectiveReductionOp::Max => dv.max(uv),
                        CollectiveReductionOp::Min => dv.min(uv),
                        CollectiveReductionOp::Product => dv.wrapping_mul(uv),
                        CollectiveReductionOp::Sum => dv.wrapping_add(uv),
                    };
                    d_ch.copy_from_slice(&nv.to_le_bytes());
                }
            }
        }
    }

    /// Executes a typed 2D row scatter (`F32`, `Bf16`, or `S32`) directly over raw bytes without `f64` round-trips,
    ///
    /// partitioning disjoint row slabs across [`super::global_gemm_worker_pool`] for large embedding tables (`rows >= 16,384` and `indices.len() >= 1,024`).
    ///
    /// # Arguments
    ///
    /// * `elem_type` - Table [`ElementType`] (`F32`, `Bf16`, or `S32`).
    /// * `table_bytes` - Input `[rows, cols]` table bytes.
    /// * `indices_i64` - Decoded row scatter indices.
    /// * `updates_bytes` - `[indices.len(), cols]` update bytes.
    /// * `rows` - Vocabulary row count.
    /// * `cols` - Feature width per row.
    /// * `overwrite` - True when updates overwrite destination cells instead of combining.
    /// * `reduce_op` - Combiner op (`Sum`, `Max`, `Min`, `Product`).
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn eval_typed_row_scatter_2d(
        elem_type: ElementType,
        table_bytes: &[u8],
        indices_i64: &[i64],
        updates_bytes: &[u8],
        rows: usize,
        cols: usize,
        overwrite: bool,
        reduce_op: CollectiveReductionOp,
    ) -> Vec<u8> {
        let mut dst = if table_bytes.len() >= vm::PARALLEL_MEMCPY_THRESHOLD_BYTES {
            let mut slab = take_large_hbm_slab_for_overwrite(table_bytes.len());
            vm::copy_bytes_parallel_fast(table_bytes, &mut slab);
            slab
        } else {
            table_bytes.to_vec()
        };
        Self::mutate_typed_row_scatter_2d_in_place(
            elem_type,
            &mut dst,
            indices_i64,
            updates_bytes,
            rows,
            cols,
            overwrite,
            reduce_op,
        );
        dst
    }

    /// Mutates a rank-2 `[rows, cols]` embedding table byte slice (`dst`) directly in-place for `F32`, `Bf16`,
    ///
    /// or `S32` elements using 8-way row-partitioned parallel workers on large tables.
    ///
    /// # Arguments
    ///
    /// * `elem_type` - Row [`ElementType`] (`F32`, `Bf16`, or `S32`).
    /// * `dst` - Mutable `[rows, cols]` destination table bytes updated in place.
    /// * `indices_i64` - Validated scatter row indices.
    /// * `updates_bytes` - `[indices_i64.len(), cols]` update bytes.
    /// * `rows` - Vocabulary row count.
    /// * `cols` - Feature width per row.
    /// * `overwrite` - `true` when updates overwrite destination cells rather than combining.
    /// * `reduce_op` - Combiner reduction op (`Sum`, `Max`, `Min`, `Product`).
    #[allow(clippy::too_many_arguments)]
    pub fn mutate_typed_row_scatter_2d_in_place(
        elem_type: ElementType,
        dst: &mut [u8],
        indices_i64: &[i64],
        updates_bytes: &[u8],
        rows: usize,
        cols: usize,
        overwrite: bool,
        reduce_op: CollectiveReductionOp,
    ) {
        if rows == 0 || cols == 0 {
            return;
        }
        let elem_bytes = elem_type.bit_size() / 8;
        let row_bytes = cols.saturating_mul(elem_bytes);

        if rows >= 16_384 && indices_i64.len().saturating_mul(cols) >= 262_144 {
            let num_parts = 8_usize;
            let rows_per_part = rows.div_ceil(num_parts);
            let dst_base_addr = dst.as_mut_ptr() as usize;
            let dst_len = dst.len();
            global_gemm_worker_pool().execute_parallel_items(num_parts, 1, |p_start, p_count| {
                for part in p_start..p_start.saturating_add(p_count) {
                    let r_lo = part.saturating_mul(rows_per_part);
                    let r_hi = (r_lo + rows_per_part).min(rows);
                    for (pos, &raw_idx) in indices_i64.iter().enumerate() {
                        let cand = usize::try_from(raw_idx.max(0)).unwrap_or(0);
                        let r = if cand < rows { cand } else { cand % rows };
                        if r >= r_lo && r < r_hi {
                            let d_off = r.saturating_mul(row_bytes);
                            let u_off = pos.saturating_mul(row_bytes);
                            let safe_len = row_bytes.min(dst_len.saturating_sub(d_off));
                            let u_row = updates_bytes.get(u_off..u_off + safe_len).unwrap_or(&[]);
                            // SAFETY: Partition `part` exclusively owns rows `[r_lo .. r_hi)`, and
                            // `d_off + safe_len <= dst_len`.
                            let d_row = unsafe {
                                std::slice::from_raw_parts_mut(
                                    (dst_base_addr + d_off.min(dst_len)) as *mut u8,
                                    safe_len,
                                )
                            };
                            Self::apply_typed_scatter_row(
                                elem_type, d_row, u_row, overwrite, reduce_op,
                            );
                        }
                    }
                }
            });
        } else {
            for (pos, &raw_idx) in indices_i64.iter().enumerate() {
                let cand = usize::try_from(raw_idx.max(0)).unwrap_or(0);
                let r = if cand < rows { cand } else { cand % rows };
                let d_off = r.saturating_mul(row_bytes);
                let u_off = pos.saturating_mul(row_bytes);
                let d_row = dst.get_mut(d_off..d_off + row_bytes).unwrap_or(&mut []);
                let u_row = updates_bytes.get(u_off..u_off + row_bytes).unwrap_or(&[]);
                Self::apply_typed_scatter_row(elem_type, d_row, u_row, overwrite, reduce_op);
            }
        }
    }

    /// Decodes and validates scatter row `ids` against `[0, attr.table_rows)`.
    ///
    /// # Arguments
    ///
    /// * `attr` - [`crate::compiler::opcode::SparseCoreEmbeddingUpdateAttr`] descriptor.
    /// * `idx_elem_type` - Scatter `ids` [`ElementType`].
    /// * `ids_bytes` - Raw scatter row index tensor bytes.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::EmbeddingScatterBoundsError`] if any index falls outside `0 .. attr.table_rows`.
    pub fn decode_and_validate_sparsecore_ids(
        attr: &crate::compiler::opcode::SparseCoreEmbeddingUpdateAttr,
        idx_elem_type: ElementType,
        ids_bytes: &[u8],
    ) -> LibTpuResult<Vec<i64>> {
        let rows = attr.table_rows;
        let width = attr.feature_width;
        let rows_i64 = i64::try_from(rows).unwrap_or(i64::MAX);
        let ids = Self::decode_signed_index_vec(idx_elem_type, ids_bytes);
        for &idx in &ids {
            if idx < 0 || idx >= rows_i64 {
                return Err(LibTpuError::EmbeddingScatterBoundsError(Box::new(
                    crate::error::EmbeddingScatterBoundsDetail {
                        table_rows: rows,
                        feature_width: width,
                        offending_index: idx,
                        reason: String::from("Scatter row index out of embedding table bounds"),
                    },
                )));
            }
        }
        Ok(ids)
    }

    /// Applies an un-elided [`TpuOpCode::SparseCoreEmbeddingUpdateFused`] scatter update directly in-place on a donated HBM table byte slice (`dst_table_bytes`) with **zero**
    ///
    /// full-table clones.
    ///
    /// # Arguments
    ///
    /// * `attr` - [`crate::compiler::opcode::SparseCoreEmbeddingUpdateAttr`] descriptor.
    /// * `elem_type` - Embedding table [`ElementType`].
    /// * `dst_table_bytes` - Donated `[table_rows, feature_width]` HBM byte slice mutated in place.
    /// * `validated_ids` - Pre-validated scatter row indices in `0 .. attr.table_rows`.
    /// * `step_bytes` - `[validated_ids.len(), feature_width]` update bytes.
    /// * `reduce_op` - Scatter combiner reduction op (`Sum`, `Max`, `Min`, `Product`).
    #[allow(clippy::too_many_arguments)]
    pub fn apply_validated_sparsecore_update_in_place(
        attr: &crate::compiler::opcode::SparseCoreEmbeddingUpdateAttr,
        elem_type: ElementType,
        dst_table_bytes: &mut [u8],
        validated_ids: &[i64],
        step_bytes: &[u8],
        reduce_op: CollectiveReductionOp,
    ) {
        let rows = attr.table_rows;
        let width = attr.feature_width;
        if matches!(
            elem_type,
            ElementType::F32 | ElementType::Bf16 | ElementType::S32
        ) {
            Self::mutate_typed_row_scatter_2d_in_place(
                elem_type,
                dst_table_bytes,
                validated_ids,
                step_bytes,
                rows,
                width,
                attr.scatter_overwrite,
                reduce_op,
            );
            return;
        }
        let elem_bytes = (elem_type.bit_size() / 8).max(1);
        let row_bytes = width.saturating_mul(elem_bytes);
        for (pos, &idx) in validated_ids.iter().enumerate() {
            let r = usize::try_from(idx.max(0)).unwrap_or(0);
            let d_off = r.saturating_mul(row_bytes);
            let u_off = pos.saturating_mul(row_bytes);
            let Some(d_slice) = dst_table_bytes.get_mut(d_off..d_off + row_bytes) else {
                continue;
            };
            let mut d_vals = elem_type.unpack_to_f64_vec(d_slice);
            let u_vals = step_bytes.get(u_off..u_off + row_bytes).map_or_else(
                || vec![0.0_f64; width],
                |sl| elem_type.unpack_to_f64_vec(sl),
            );
            for (slot, &uv) in d_vals.iter_mut().zip(u_vals.iter()) {
                *slot = if attr.scatter_overwrite {
                    uv
                } else {
                    match reduce_op {
                        CollectiveReductionOp::Max => slot.max(uv),
                        CollectiveReductionOp::Min => slot.min(uv),
                        CollectiveReductionOp::Product => *slot * uv,
                        CollectiveReductionOp::Sum => *slot + uv,
                    }
                };
            }
            let packed = elem_type.pack_from_f64_slice(&d_vals);
            let copy_len = d_slice.len().min(packed.len());
            d_slice
                .get_mut(..copy_len)
                .zip(packed.get(..copy_len))
                .into_iter()
                .for_each(|(dst_sub, src_sub)| dst_sub.copy_from_slice(src_sub));
        }
    }

    /// Evaluates the probed-row (`attr.has_probe_gather == true`) path of [`TpuOpCode::SparseCoreEmbeddingUpdateFused`],
    ///
    /// eliding full-table cloning by computing deduplicated scatter deltas only for the rows requested by `probe_ids`.
    ///
    /// # Arguments
    ///
    /// * `attr` - [`crate::compiler::opcode::SparseCoreEmbeddingUpdateAttr`] descriptor.
    /// * `elem_type` - Embedding table [`ElementType`].
    /// * `probe_idx_elem_type` - `probe_ids` [`ElementType`].
    /// * `table_bytes` - Borrowed `[table_rows, feature_width]` embedding table bytes.
    /// * `ids` - Validated scatter row indices in `0 .. table_rows`.
    /// * `step_bytes` - Borrowed `[ids.len(), feature_width]` optimizer step bytes.
    /// * `probe_raw` - Borrowed `probe_ids` tensor bytes.
    /// * `reduce_op` - Scatter combiner reduction op (`Sum`, `Max`, `Min`, `Product`).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::EmbeddingScatterBoundsError`] if any index in `probe_ids` falls
    /// outside `0 .. attr.table_rows`.
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    pub(crate) fn eval_probed_sparsecore_embedding_update(
        attr: &crate::compiler::opcode::SparseCoreEmbeddingUpdateAttr,
        elem_type: ElementType,
        probe_idx_elem_type: ElementType,
        table_bytes: &[u8],
        ids: &[i64],
        step_bytes: &[u8],
        probe_raw: &[u8],
        reduce_op: CollectiveReductionOp,
    ) -> LibTpuResult<Vec<u8>> {
        let rows = attr.table_rows;
        let width = attr.feature_width;
        let rows_i64 = i64::try_from(rows).unwrap_or(i64::MAX);
        let probe_ids = Self::decode_signed_index_vec(probe_idx_elem_type, probe_raw);
        for &p_idx in &probe_ids {
            if p_idx < 0 || p_idx >= rows_i64 {
                return Err(LibTpuError::EmbeddingScatterBoundsError(Box::new(
                    crate::error::EmbeddingScatterBoundsDetail {
                        table_rows: rows,
                        feature_width: width,
                        offending_index: p_idx,
                        reason: String::from("Probe gather index out of embedding table bounds"),
                    },
                )));
            }
        }
        let elem_bytes = (elem_type.bit_size() / 8).max(1);
        let row_bytes = width.saturating_mul(elem_bytes);
        let col_start = attr.probe_col_start.min(width);
        let col_limit = attr.probe_col_limit.min(width).max(col_start);
        let col_stride = attr.probe_col_stride.max(1);
        let out_cols = (col_start..col_limit).step_by(col_stride).count();

        if elem_type == ElementType::F32 {
            let cap = (probe_ids.len().saturating_mul(2))
                .next_power_of_two()
                .max(64);
            let mask = cap - 1;
            let mut slot_table: Vec<(usize, usize)> = vec![(usize::MAX, 0); cap];
            let mut probe_slot_bases: Vec<usize> = Vec::with_capacity(probe_ids.len());
            let mut row_buf: Vec<f32> = Vec::with_capacity(probe_ids.len().saturating_mul(width));
            let mut bloom = 0_u64;
            for &p_idx in &probe_ids {
                let r = usize::try_from(p_idx).unwrap_or(0);
                let mut h = usize::try_from(
                    (r as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15_u64) & (mask as u64),
                )
                .unwrap_or(0);
                let slot_base = loop {
                    let entry = slot_table.get(h).copied().unwrap_or((usize::MAX, 0));
                    if entry.0 == r {
                        break entry.1;
                    }
                    if entry.0 == usize::MAX {
                        let base = row_buf.len();
                        slot_table
                            .get_mut(h)
                            .into_iter()
                            .for_each(|cell| *cell = (r, base));
                        bloom |= 1_u64 << ((r.wrapping_mul(0x9E37_79B1)) >> (usize::BITS - 6));
                        let off = r.saturating_mul(row_bytes);
                        row_buf.resize(base + width, 0.0_f32);
                        if let Some((sl, dst_f32)) = table_bytes
                            .get(off..off + row_bytes)
                            .zip(row_buf.get_mut(base..base + width))
                        {
                            bytemuck::cast_slice_mut::<f32, u8>(dst_f32).copy_from_slice(sl);
                        }
                        break base;
                    }
                    h = (h + 1) & mask;
                };
                probe_slot_bases.push(slot_base);
            }
            for (pos, &idx) in ids.iter().enumerate() {
                let r = usize::try_from(idx).unwrap_or(0);
                let bit = 1_u64 << ((r.wrapping_mul(0x9E37_79B1)) >> (usize::BITS - 6));
                if (bloom & bit) == 0 {
                    continue;
                }
                let mut h = usize::try_from(
                    (r as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15_u64) & (mask as u64),
                )
                .unwrap_or(0);
                let found_base = loop {
                    let entry = slot_table.get(h).copied().unwrap_or((usize::MAX, 0));
                    if entry.0 == r {
                        break Some(entry.1);
                    }
                    if entry.0 == usize::MAX {
                        break None;
                    }
                    h = (h + 1) & mask;
                };
                if let Some(slot_base) = found_base {
                    let u_off = pos.saturating_mul(row_bytes);
                    let u_sl = step_bytes.get(u_off..u_off + row_bytes).unwrap_or(&[]);
                    let dst_row = row_buf
                        .get_mut(slot_base..slot_base + width)
                        .unwrap_or(&mut []);
                    Self::apply_typed_scatter_row(
                        ElementType::F32,
                        bytemuck::cast_slice_mut::<f32, u8>(dst_row),
                        u_sl,
                        attr.scatter_overwrite,
                        reduce_op,
                    );
                }
            }
            let total_out_bytes = probe_ids.len().saturating_mul(out_cols).saturating_mul(4);
            if col_stride == 1 && out_cols > 0 {
                let mut out_bytes = take_large_hbm_slab_for_overwrite(total_out_bytes);
                let row_out_bytes = out_cols.saturating_mul(4);
                for (&slot_base, dst_chunk) in probe_slot_bases
                    .iter()
                    .zip(out_bytes.chunks_exact_mut(row_out_bytes))
                {
                    let src_sub = row_buf
                        .get(slot_base + col_start..slot_base + col_start + out_cols)
                        .unwrap_or(&[]);
                    dst_chunk.copy_from_slice(bytemuck::cast_slice::<f32, u8>(src_sub));
                }
                return Ok(out_bytes);
            }
            let mut out_bytes = Vec::with_capacity(total_out_bytes);
            for &slot_base in &probe_slot_bases {
                for c in (col_start..col_limit).step_by(col_stride) {
                    let fv = row_buf.get(slot_base + c).copied().unwrap_or(0.0_f32);
                    out_bytes.extend_from_slice(&fv.to_le_bytes());
                }
            }
            return Ok(out_bytes);
        }

        let mut active_rows: BTreeMap<usize, Vec<f64>> = BTreeMap::new();
        for &p_idx in &probe_ids {
            let r = usize::try_from(p_idx).unwrap_or(0);
            active_rows.entry(r).or_insert_with(|| {
                let off = r.saturating_mul(row_bytes);
                table_bytes.get(off..off + row_bytes).map_or_else(
                    || vec![0.0_f64; width],
                    |sl| elem_type.unpack_to_f64_vec(sl),
                )
            });
        }
        for (pos, &idx) in ids.iter().enumerate() {
            let r = usize::try_from(idx).unwrap_or(0);
            if let Some(row_vals) = active_rows.get_mut(&r) {
                let u_off = pos.saturating_mul(row_bytes);
                let u_vals = step_bytes.get(u_off..u_off + row_bytes).map_or_else(
                    || vec![0.0_f64; width],
                    |sl| elem_type.unpack_to_f64_vec(sl),
                );
                for (dst_cell, &uv) in row_vals.iter_mut().zip(u_vals.iter()) {
                    *dst_cell = if attr.scatter_overwrite {
                        uv
                    } else {
                        match reduce_op {
                            CollectiveReductionOp::Max => dst_cell.max(uv),
                            CollectiveReductionOp::Min => dst_cell.min(uv),
                            CollectiveReductionOp::Product => *dst_cell * uv,
                            CollectiveReductionOp::Sum => *dst_cell + uv,
                        }
                    };
                }
            }
        }
        let mut out_f64 = Vec::with_capacity(probe_ids.len().saturating_mul(out_cols));
        for &p_idx in &probe_ids {
            let r = usize::try_from(p_idx).unwrap_or(0);
            active_rows.get(&r).into_iter().for_each(|row_vals| {
                for c in (col_start..col_limit).step_by(col_stride) {
                    out_f64.push(row_vals.get(c).copied().unwrap_or(0.0));
                }
            });
        }
        Ok(elem_type.pack_from_f64_slice(&out_f64))
    }

    /// Evaluates [`TpuOpCode::SparseCoreEmbeddingUpdateFused`] with strict `[0, table_rows)` index bounds checking ([`LibTpuError::EmbeddingScatterBoundsError`]) and
    ///
    /// probed-row `64 MiB` table-clone elision when `attr.has_probe_gather == true`.
    ///
    /// # Arguments
    ///
    /// * `attr` - [`crate::compiler::opcode::SparseCoreEmbeddingUpdateAttr`] descriptor.
    /// * `elem_type` - Embedding table [`ElementType`].
    /// * `idx_elem_type` - Scatter `ids` [`ElementType`].
    /// * `probe_idx_elem_type` - Optional `probe_ids` [`ElementType`].
    /// * `operands` - `[table, ids, step]` or `[table, ids, step, probe_ids]`.
    /// * `reduce_op` - Scatter combiner reduction op (`Sum`, `Max`, `Min`, `Product`).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::EmbeddingScatterBoundsError`] if any index in `ids` or `probe_ids`
    /// falls outside `0 .. attr.table_rows`.
    pub fn eval_sparsecore_embedding_update_checked(
        attr: &crate::compiler::opcode::SparseCoreEmbeddingUpdateAttr,
        elem_type: ElementType,
        idx_elem_type: ElementType,
        probe_idx_elem_type: ElementType,
        operands: &[&[u8]],
        reduce_op: CollectiveReductionOp,
    ) -> LibTpuResult<Vec<u8>> {
        let table_bytes = operands.first().copied().unwrap_or(&[]);
        let ids_bytes = operands.get(1).copied().unwrap_or(&[]);
        let step_bytes = operands.get(2).copied().unwrap_or(&[]);
        let rows = attr.table_rows;
        let width = attr.feature_width;
        let ids = Self::decode_and_validate_sparsecore_ids(attr, idx_elem_type, ids_bytes)?;

        if attr.has_probe_gather {
            let probe_raw = operands.get(3).copied().unwrap_or(&[]);
            return Self::eval_probed_sparsecore_embedding_update(
                attr,
                elem_type,
                probe_idx_elem_type,
                table_bytes,
                &ids,
                step_bytes,
                probe_raw,
                reduce_op,
            );
        }

        if matches!(
            elem_type,
            ElementType::F32 | ElementType::Bf16 | ElementType::S32
        ) {
            return Ok(Self::eval_typed_row_scatter_2d(
                elem_type,
                table_bytes,
                &ids,
                step_bytes,
                rows,
                width,
                attr.scatter_overwrite,
                reduce_op,
            ));
        }
        let mut dst = elem_type.unpack_to_f64_vec(table_bytes);
        let step_vals = elem_type.unpack_to_f64_vec(step_bytes);
        for (pos, &idx) in ids.iter().enumerate() {
            let r = usize::try_from(idx).unwrap_or(0);
            for c in 0..width {
                let uv = step_vals.get(pos * width + c).copied().unwrap_or(0.0);
                for slot in dst.iter_mut().skip(r * width + c).take(1) {
                    *slot = if attr.scatter_overwrite {
                        uv
                    } else {
                        match reduce_op {
                            CollectiveReductionOp::Max => slot.max(uv),
                            CollectiveReductionOp::Min => slot.min(uv),
                            CollectiveReductionOp::Product => *slot * uv,
                            CollectiveReductionOp::Sum => *slot + uv,
                        }
                    };
                }
            }
        }
        Ok(elem_type.pack_from_f64_slice(&dst))
    }

    /// Evaluates built-in linear algebra custom calls (`Qr`, `Eigh`, `Lu`) in pure Rust.
    ///
    /// For `"Eigh"`, runs cyclic Jacobi symmetric eigenvalue decomposition across any $N\times N$
    /// matrix ($N \ge 1$), storing sorted eigenvalues on the diagonal of the returned matrix.
    ///
    /// # Arguments
    ///
    /// * `target` - Custom call target name (`"Qr"`, `"Eigh"`, `"Lu"`).
    /// * `out_elem_type` - Output [`ElementType`].
    /// * `b0` - Input matrix byte buffer.
    #[allow(clippy::too_many_lines)]
    pub(crate) fn eval_linalg_custom_call(
        target: &str,
        out_elem_type: ElementType,
        b0: &[u8],
    ) -> Vec<u8> {
        let vals = out_elem_type.unpack_to_f64_vec(b0);
        let n = vals.len().isqrt().max(1);
        let lower_target = target.trim().to_ascii_lowercase();
        if lower_target.contains("qr") {
            let mut q = vals;
            for col in 0..n {
                for prev in 0..col {
                    let mut dot = 0.0_f64;
                    for row in 0..n {
                        let qp = q.get(row * n + prev).copied().unwrap_or(0.0);
                        let qc = q.get(row * n + col).copied().unwrap_or(0.0);
                        dot = qp.mul_add(qc, dot);
                    }
                    for row in 0..n {
                        let p_val = q.get(row * n + prev).copied().unwrap_or(0.0);
                        q.get_mut(row * n + col).into_iter().for_each(|slot| {
                            *slot = dot.mul_add(-p_val, *slot);
                        });
                    }
                }
                let mut norm_sq = 0.0_f64;
                for row in 0..n {
                    let v = q.get(row * n + col).copied().unwrap_or(0.0);
                    norm_sq = v.mul_add(v, norm_sq);
                }
                let norm = norm_sq.sqrt().max(1e-12);
                for row in 0..n {
                    q.get_mut(row * n + col).into_iter().for_each(|slot| {
                        *slot /= norm;
                    });
                }
            }
            return out_elem_type.pack_from_f64_slice(&q);
        }
        if lower_target.contains("eigh") {
            let mut mat = vals.clone();
            for _sweep in 0..16 {
                for p_idx in 0..n {
                    for q_idx in (p_idx + 1)..n {
                        let apq = mat.get(p_idx * n + q_idx).copied().unwrap_or(0.0);
                        if apq.abs() <= 1e-12 {
                            continue;
                        }
                        let app = mat.get(p_idx * n + p_idx).copied().unwrap_or(0.0);
                        let aqq = mat.get(q_idx * n + q_idx).copied().unwrap_or(0.0);
                        let tau = (aqq - app) / (2.0 * apq);
                        let tan_theta = if tau >= 0.0 {
                            1.0 / (tau + f64::mul_add(tau, tau, 1.0).sqrt())
                        } else {
                            -1.0 / (-tau + f64::mul_add(tau, tau, 1.0).sqrt())
                        };
                        let cos_theta = 1.0 / f64::mul_add(tan_theta, tan_theta, 1.0).sqrt();
                        let sin_theta = tan_theta * cos_theta;
                        mat.get_mut(p_idx * n + p_idx)
                            .into_iter()
                            .for_each(|slot| *slot = f64::mul_add(tan_theta, -apq, app));
                        mat.get_mut(q_idx * n + q_idx)
                            .into_iter()
                            .for_each(|slot| *slot = f64::mul_add(tan_theta, apq, aqq));
                        mat.get_mut(p_idx * n + q_idx)
                            .into_iter()
                            .for_each(|slot| *slot = 0.0);
                        mat.get_mut(q_idx * n + p_idx)
                            .into_iter()
                            .for_each(|slot| *slot = 0.0);
                        for row_idx in 0..n {
                            if row_idx != p_idx && row_idx != q_idx {
                                let arp = mat.get(row_idx * n + p_idx).copied().unwrap_or(0.0);
                                let arq = mat.get(row_idx * n + q_idx).copied().unwrap_or(0.0);
                                let rot_p = f64::mul_add(sin_theta, -arq, cos_theta * arp);
                                let rot_q = f64::mul_add(cos_theta, arq, sin_theta * arp);
                                mat.get_mut(row_idx * n + p_idx)
                                    .into_iter()
                                    .for_each(|slot| *slot = rot_p);
                                mat.get_mut(p_idx * n + row_idx)
                                    .into_iter()
                                    .for_each(|slot| *slot = rot_p);
                                mat.get_mut(row_idx * n + q_idx)
                                    .into_iter()
                                    .for_each(|slot| *slot = rot_q);
                                mat.get_mut(q_idx * n + row_idx)
                                    .into_iter()
                                    .for_each(|slot| *slot = rot_q);
                            }
                        }
                    }
                }
            }
            let mut diag: Vec<f64> = (0..n)
                .map(|i| mat.get(i * n + i).copied().unwrap_or(0.0))
                .collect();
            diag.sort_by(f64::total_cmp);
            let mut out = vals;
            for (i, &eig) in diag.iter().enumerate() {
                out.get_mut(i * n + i)
                    .into_iter()
                    .for_each(|slot| *slot = eig);
            }
            return out_elem_type.pack_from_f64_slice(&out);
        }
        let mut lu = vals;
        for i in 0..n {
            let pivot = lu.get(i * n + i).copied().unwrap_or(1.0).max(1e-12);
            for j in (i + 1)..n {
                lu.get_mut(j * n + i).into_iter().for_each(|slot| {
                    *slot /= pivot;
                });
                let mult = lu.get(j * n + i).copied().unwrap_or(0.0);
                for k in (i + 1)..n {
                    let u_ik = lu.get(i * n + k).copied().unwrap_or(0.0);
                    lu.get_mut(j * n + k).into_iter().for_each(|slot| {
                        *slot = mult.mul_add(-u_ik, *slot);
                    });
                }
            }
        }
        out_elem_type.pack_from_f64_slice(&lu)
    }
}

/// Coverage tests for donated 2-table Adagrad detection/execution, parallel 2D scatter, and strided probed updates.
#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod sparsecore_linalg_eval_cov_tests {
    #[allow(clippy::wildcard_imports)]
    use super::*;
    use crate::compiler::opcode::SparseCoreEmbeddingUpdateAttr;
    use crate::compiler::{
        FusedElementwiseDag, FusedExternalInputStride, FusedMicroInstruction, FusedOperandSource,
        TpuInstructionBundle,
    };

    /// Builds a test [`Shape`] with default TPU tiled layout.
    ///
    /// # Arguments
    ///
    /// * `element_type` - Tensor [`ElementType`].
    /// * `dims` - Dimension extents.
    fn make_shape(element_type: ElementType, dims: Vec<i64>) -> Shape {
        let rank = dims.len();
        Shape {
            element_type,
            dims,
            dynamic_dims: vec![false; rank],
            layout: MemoryLayout::default_tpu_tiled(rank),
        }
    }

    /// Builds a baseline valid [`CompiledProgram`] for [`SimulatedTpuHal::detect_donated_2table_adagrad_spec`].
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if seed MLIR compilation fails.
    fn make_base_adagrad_prog() -> LibTpuResult<CompiledProgram> {
        let mut prog = CompiledProgram::compile(
            "mlir",
            b"module { func.func @main(%x: tensor<4xf32>) -> tensor<4xf32> { return %x : tensor<4xf32> } }",
            &[],
        )?;
        let tbl_sh = make_shape(ElementType::F32, vec![4_096, 4]);
        let ix_sh = make_shape(ElementType::S32, vec![2]);
        let gr_sh = make_shape(ElementType::F32, vec![2, 4]);
        prog.parameter_shapes = vec![tbl_sh.clone(), tbl_sh.clone(), ix_sh, gr_sh];
        prog.output_shapes = vec![tbl_sh.clone(), tbl_sh];
        prog.output_slots = vec![20, 21];
        prog.sealed_resident_hash64 = 0;
        let mk_b = |opcode: TpuOpCode, ops: Vec<usize>, out: usize, attrs: InstructionAttrs| {
            TpuInstructionBundle {
                pc_offset: 0,
                opcode,
                operand_slots: ops,
                output_slot: out,
                sync_flag_id: 0,
                attrs,
            }
        };
        prog.instruction_bundles = vec![
            mk_b(
                TpuOpCode::Constant,
                Vec::new(),
                4,
                InstructionAttrs {
                    constant_bytes: (-0.05_f32).to_le_bytes().to_vec(),
                    ..InstructionAttrs::default()
                },
            ),
            mk_b(
                TpuOpCode::Constant,
                Vec::new(),
                5,
                InstructionAttrs {
                    constant_bytes: 1.0e-6_f32.to_le_bytes().to_vec(),
                    ..InstructionAttrs::default()
                },
            ),
            mk_b(
                TpuOpCode::BroadcastInDim,
                vec![4],
                6,
                InstructionAttrs::default(),
            ),
            mk_b(
                TpuOpCode::Scatter,
                vec![1, 2, 3],
                11,
                InstructionAttrs {
                    reduce_op_kind: CollectiveReductionOp::Sum,
                    ..InstructionAttrs::default()
                },
            ),
            mk_b(
                TpuOpCode::Gather,
                vec![11, 2],
                12,
                InstructionAttrs::default(),
            ),
            mk_b(
                TpuOpCode::CompareLt,
                vec![2, 2],
                13,
                InstructionAttrs::default(),
            ),
            mk_b(TpuOpCode::Sqrt, vec![12], 14, InstructionAttrs::default()),
            mk_b(
                TpuOpCode::AddF32,
                vec![14, 5],
                15,
                InstructionAttrs::default(),
            ),
            mk_b(
                TpuOpCode::MulF32,
                vec![3, 6],
                16,
                InstructionAttrs::default(),
            ),
            mk_b(
                TpuOpCode::DivF32,
                vec![16, 15],
                17,
                InstructionAttrs::default(),
            ),
            mk_b(
                TpuOpCode::Scatter,
                vec![0, 2, 17],
                10,
                InstructionAttrs {
                    reduce_op_kind: CollectiveReductionOp::Sum,
                    ..InstructionAttrs::default()
                },
            ),
            mk_b(
                TpuOpCode::Identity,
                vec![10],
                20,
                InstructionAttrs::default(),
            ),
            mk_b(
                TpuOpCode::WaitDma,
                vec![11],
                21,
                InstructionAttrs::default(),
            ),
        ];
        Ok(prog)
    }

    /// Exercises shape and caching branches in `detect_donated_2table_adagrad_spec`.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if seed compilation fails.
    #[test]
    fn test_detect_donated_2table_adagrad_spec_shape_branches() -> LibTpuResult<()> {
        let base = make_base_adagrad_prog()?;
        let spec0 = SimulatedTpuHal::detect_donated_2table_adagrad_spec(&base);
        assert!(spec0.is_some_and(|s| s.wraps_negative_indices && s.table_rows == 4_096));

        let mut cached_prog = base.clone();
        cached_prog.sealed_resident_hash64 = 0x7788_99AA_BBCC_DDEE;
        let miss_res = SimulatedTpuHal::detect_donated_2table_adagrad_spec(&cached_prog);
        let hit_res = SimulatedTpuHal::detect_donated_2table_adagrad_spec(&cached_prog);
        assert_eq!(miss_res, hit_res);

        let mut p_params = base.clone();
        p_params.parameter_shapes.pop();
        assert!(SimulatedTpuHal::detect_donated_2table_adagrad_spec(&p_params).is_none());

        let mut p_osh = base.clone();
        p_osh.output_shapes.pop();
        assert!(SimulatedTpuHal::detect_donated_2table_adagrad_spec(&p_osh).is_none());

        let mut p_out_slots = base.clone();
        p_out_slots.output_slots.pop();
        assert!(SimulatedTpuHal::detect_donated_2table_adagrad_spec(&p_out_slots).is_none());

        let t_ok = make_shape(ElementType::F32, vec![4_096, 4]);
        let ix_ok = make_shape(ElementType::S32, vec![2]);
        let gr_ok = make_shape(ElementType::F32, vec![2, 4]);
        for (params, outs) in [
            (
                vec![
                    make_shape(ElementType::S32, vec![4_096, 4]),
                    t_ok.clone(),
                    ix_ok.clone(),
                    gr_ok.clone(),
                ],
                vec![t_ok.clone(), t_ok.clone()],
            ),
            (
                vec![
                    t_ok.clone(),
                    make_shape(ElementType::S32, vec![4_096, 4]),
                    ix_ok.clone(),
                    gr_ok.clone(),
                ],
                vec![t_ok.clone(), t_ok.clone()],
            ),
            (
                vec![
                    t_ok.clone(),
                    t_ok.clone(),
                    make_shape(ElementType::F32, vec![2]),
                    gr_ok.clone(),
                ],
                vec![t_ok.clone(), t_ok.clone()],
            ),
            (
                vec![
                    t_ok.clone(),
                    t_ok.clone(),
                    ix_ok.clone(),
                    make_shape(ElementType::S32, vec![2, 4]),
                ],
                vec![t_ok.clone(), t_ok.clone()],
            ),
            (
                vec![t_ok.clone(), t_ok.clone(), ix_ok.clone(), gr_ok.clone()],
                vec![make_shape(ElementType::F32, vec![4_096, 8]), t_ok.clone()],
            ),
            (
                vec![t_ok.clone(), t_ok.clone(), ix_ok.clone(), gr_ok.clone()],
                vec![t_ok.clone(), make_shape(ElementType::F32, vec![4_096, 8])],
            ),
            (
                vec![
                    t_ok.clone(),
                    make_shape(ElementType::F32, vec![4_096, 8]),
                    ix_ok.clone(),
                    gr_ok.clone(),
                ],
                vec![t_ok.clone(), make_shape(ElementType::F32, vec![4_096, 8])],
            ),
            (
                vec![
                    make_shape(ElementType::F32, vec![4_096]),
                    make_shape(ElementType::F32, vec![4_096]),
                    ix_ok.clone(),
                    gr_ok.clone(),
                ],
                vec![
                    make_shape(ElementType::F32, vec![4_096]),
                    make_shape(ElementType::F32, vec![4_096]),
                ],
            ),
            (
                vec![
                    t_ok.clone(),
                    t_ok.clone(),
                    make_shape(ElementType::S32, vec![2, 1]),
                    gr_ok.clone(),
                ],
                vec![t_ok.clone(), t_ok.clone()],
            ),
            (
                vec![
                    t_ok.clone(),
                    t_ok.clone(),
                    ix_ok.clone(),
                    make_shape(ElementType::F32, vec![2, 8]),
                ],
                vec![t_ok.clone(), t_ok.clone()],
            ),
            (
                vec![
                    make_shape(ElementType::F32, vec![128, 4]),
                    make_shape(ElementType::F32, vec![128, 4]),
                    ix_ok.clone(),
                    gr_ok,
                ],
                vec![
                    make_shape(ElementType::F32, vec![128, 4]),
                    make_shape(ElementType::F32, vec![128, 4]),
                ],
            ),
            (
                vec![
                    make_shape(ElementType::F32, vec![4_096, 0]),
                    make_shape(ElementType::F32, vec![4_096, 0]),
                    ix_ok,
                    make_shape(ElementType::F32, vec![2, 0]),
                ],
                vec![
                    make_shape(ElementType::F32, vec![4_096, 0]),
                    make_shape(ElementType::F32, vec![4_096, 0]),
                ],
            ),
            (
                vec![
                    t_ok.clone(),
                    t_ok.clone(),
                    make_shape(ElementType::S32, vec![0]),
                    make_shape(ElementType::F32, vec![0, 4]),
                ],
                vec![t_ok.clone(), t_ok],
            ),
        ] {
            let mut p = base.clone();
            p.parameter_shapes = params;
            p.output_shapes = outs;
            assert!(SimulatedTpuHal::detect_donated_2table_adagrad_spec(&p).is_none());
        }
        Ok(())
    }

    /// Exercises `resolve_slot` and constant-propagation edge cases in `detect_donated_2table_adagrad_spec`.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if seed compilation fails.
    #[test]
    fn test_detect_donated_2table_adagrad_spec_slot_and_const_branches() -> LibTpuResult<()> {
        let mut p_edges = make_base_adagrad_prog()?;
        p_edges.instruction_bundles.insert(
            0,
            TpuInstructionBundle {
                pc_offset: 0,
                opcode: TpuOpCode::Constant,
                operand_slots: Vec::new(),
                output_slot: 30,
                sync_flag_id: 0,
                attrs: InstructionAttrs {
                    constant_bytes: vec![1_u8, 2],
                    ..InstructionAttrs::default()
                },
            },
        );
        p_edges.instruction_bundles.insert(
            1,
            TpuInstructionBundle {
                pc_offset: 0,
                opcode: TpuOpCode::Constant,
                operand_slots: Vec::new(),
                output_slot: 31,
                sync_flag_id: 0,
                attrs: InstructionAttrs {
                    constant_bytes: vec![0_u8; 8],
                    ..InstructionAttrs::default()
                },
            },
        );
        p_edges.instruction_bundles.insert(
            2,
            TpuInstructionBundle {
                pc_offset: 0,
                opcode: TpuOpCode::BroadcastInDim,
                operand_slots: vec![0, 1],
                output_slot: 32,
                sync_flag_id: 0,
                attrs: InstructionAttrs::default(),
            },
        );
        p_edges.instruction_bundles.insert(
            3,
            TpuInstructionBundle {
                pc_offset: 0,
                opcode: TpuOpCode::Reshape,
                operand_slots: vec![99],
                output_slot: 33,
                sync_flag_id: 0,
                attrs: InstructionAttrs::default(),
            },
        );
        let mut p_empty_id = p_edges.clone();
        p_empty_id.instruction_bundles.push(TpuInstructionBundle {
            pc_offset: 0,
            opcode: TpuOpCode::Identity,
            operand_slots: Vec::new(),
            output_slot: 20,
            sync_flag_id: 0,
            attrs: InstructionAttrs::default(),
        });
        assert!(SimulatedTpuHal::detect_donated_2table_adagrad_spec(&p_empty_id).is_none());

        let mut p_self_id = p_edges;
        p_self_id.instruction_bundles.push(TpuInstructionBundle {
            pc_offset: 0,
            opcode: TpuOpCode::Identity,
            operand_slots: vec![20],
            output_slot: 20,
            sync_flag_id: 0,
            attrs: InstructionAttrs::default(),
        });
        assert!(SimulatedTpuHal::detect_donated_2table_adagrad_spec(&p_self_id).is_none());
        Ok(())
    }

    /// Exercises `SparseCoreEmbeddingUpdateFused` and completeness rejections in `detect_donated_2table_adagrad_spec`.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if seed compilation fails.
    #[test]
    fn test_detect_donated_2table_adagrad_spec_sc_and_completeness_rejections() -> LibTpuResult<()>
    {
        let base = make_base_adagrad_prog()?;
        let sc_base = SparseCoreEmbeddingUpdateAttr {
            table_rows: 4_096,
            feature_width: 4,
            scatter_overwrite: false,
            has_probe_gather: false,
            probe_col_start: 0,
            probe_col_limit: 4,
            probe_col_stride: 1,
        };
        let mk_sc = |op0: usize,
                     out: usize,
                     sc: SparseCoreEmbeddingUpdateAttr,
                     red: CollectiveReductionOp| {
            TpuInstructionBundle {
                pc_offset: 0,
                opcode: TpuOpCode::SparseCoreEmbeddingUpdateFused,
                operand_slots: vec![op0, 2, 3],
                output_slot: out,
                sync_flag_id: 0,
                attrs: InstructionAttrs {
                    reduce_op_kind: red,
                    sparsecore_embedding_update: Some(Box::new(sc)),
                    ..InstructionAttrs::default()
                },
            }
        };

        for bad_sc in [
            mk_sc(
                0,
                20,
                SparseCoreEmbeddingUpdateAttr {
                    scatter_overwrite: true,
                    ..sc_base.clone()
                },
                CollectiveReductionOp::Sum,
            ),
            mk_sc(
                0,
                20,
                SparseCoreEmbeddingUpdateAttr {
                    has_probe_gather: true,
                    ..sc_base.clone()
                },
                CollectiveReductionOp::Sum,
            ),
            mk_sc(0, 20, sc_base.clone(), CollectiveReductionOp::Max),
            mk_sc(0, 99, sc_base.clone(), CollectiveReductionOp::Sum),
            mk_sc(1, 99, sc_base.clone(), CollectiveReductionOp::Sum),
            mk_sc(2, 20, sc_base, CollectiveReductionOp::Sum),
        ] {
            let mut p = base.clone();
            p.instruction_bundles = vec![bad_sc];
            assert!(SimulatedTpuHal::detect_donated_2table_adagrad_spec(&p).is_none());
        }

        for drop_slot in [10_usize, 11, 12, 14, 17] {
            let mut p_miss = base.clone();
            p_miss
                .instruction_bundles
                .retain(|b| b.output_slot != drop_slot);
            assert!(SimulatedTpuHal::detect_donated_2table_adagrad_spec(&p_miss).is_none());
        }
        Ok(())
    }

    /// Exercises `FusedElementwise` DAG constant/opcode extraction in `detect_donated_2table_adagrad_spec`.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if seed compilation fails.
    #[test]
    fn test_detect_donated_2table_adagrad_spec_fused_dag_extraction() -> LibTpuResult<()> {
        let base = make_base_adagrad_prog()?;
        let sc_base = SparseCoreEmbeddingUpdateAttr {
            table_rows: 4_096,
            feature_width: 4,
            scatter_overwrite: false,
            has_probe_gather: false,
            probe_col_start: 0,
            probe_col_limit: 4,
            probe_col_stride: 1,
        };
        let mk_sc =
            |op0: usize, out: usize, sc: SparseCoreEmbeddingUpdateAttr| TpuInstructionBundle {
                pc_offset: 0,
                opcode: TpuOpCode::SparseCoreEmbeddingUpdateFused,
                operand_slots: vec![op0, 2, 3],
                output_slot: out,
                sync_flag_id: 0,
                attrs: InstructionAttrs {
                    reduce_op_kind: CollectiveReductionOp::Sum,
                    sparsecore_embedding_update: Some(Box::new(sc)),
                    ..InstructionAttrs::default()
                },
            };
        let dag = FusedElementwiseDag {
            kind: crate::types::FusionKind::LoopElementwise,
            region_id: crate::types::FusionRegionId(0),
            output_elems: 8,
            num_local_regs: 2,
            output_reg: 0,
            external_strides: vec![
                FusedExternalInputStride::contiguous(8),
                FusedExternalInputStride::scalar(8),
            ],
            ops: vec![
                FusedMicroInstruction {
                    opcode: TpuOpCode::Sqrt,
                    dst_reg: 0,
                    src0: FusedOperandSource::ExternalInput(0),
                    src1: FusedOperandSource::LocalReg(0),
                    src2: FusedOperandSource::LocalReg(0),
                    cmp_dir: 0,
                },
                FusedMicroInstruction {
                    opcode: TpuOpCode::AddF32,
                    dst_reg: 0,
                    src0: FusedOperandSource::ExternalInput(0),
                    src1: FusedOperandSource::ExternalInput(1),
                    src2: FusedOperandSource::LocalReg(0),
                    cmp_dir: 0,
                },
                FusedMicroInstruction {
                    opcode: TpuOpCode::MulF32,
                    dst_reg: 1,
                    src0: FusedOperandSource::LocalReg(0),
                    src1: FusedOperandSource::from_const_f32(-0.05_f32),
                    src2: FusedOperandSource::LocalReg(0),
                    cmp_dir: 0,
                },
                FusedMicroInstruction {
                    opcode: TpuOpCode::SubF32,
                    dst_reg: 1,
                    src0: FusedOperandSource::LocalReg(1),
                    src1: FusedOperandSource::LocalReg(0),
                    src2: FusedOperandSource::LocalReg(0),
                    cmp_dir: 0,
                },
                FusedMicroInstruction {
                    opcode: TpuOpCode::DivF32,
                    dst_reg: 0,
                    src0: FusedOperandSource::LocalReg(1),
                    src1: FusedOperandSource::LocalReg(0),
                    src2: FusedOperandSource::LocalReg(0),
                    cmp_dir: 0,
                },
            ],
        };
        let mut p_dag = base;
        p_dag.output_slots = vec![20, 21];
        p_dag.instruction_bundles = vec![
            TpuInstructionBundle {
                pc_offset: 0,
                opcode: TpuOpCode::Constant,
                operand_slots: Vec::new(),
                output_slot: 5,
                sync_flag_id: 0,
                attrs: InstructionAttrs {
                    constant_bytes: 1.0e-6_f32.to_le_bytes().to_vec(),
                    ..InstructionAttrs::default()
                },
            },
            mk_sc(1, 21, sc_base.clone()),
            TpuInstructionBundle {
                pc_offset: 0,
                opcode: TpuOpCode::Gather,
                operand_slots: vec![21, 2],
                output_slot: 12,
                sync_flag_id: 0,
                attrs: InstructionAttrs::default(),
            },
            TpuInstructionBundle {
                pc_offset: 0,
                opcode: TpuOpCode::FusedElementwise,
                operand_slots: vec![12],
                output_slot: 13,
                sync_flag_id: 0,
                attrs: InstructionAttrs::default(),
            },
            TpuInstructionBundle {
                pc_offset: 0,
                opcode: TpuOpCode::FusedElementwise,
                operand_slots: vec![12, 5],
                output_slot: 17,
                sync_flag_id: 0,
                attrs: InstructionAttrs {
                    fused_dag: Some(dag),
                    ..InstructionAttrs::default()
                },
            },
            mk_sc(0, 20, sc_base),
        ];
        assert!(SimulatedTpuHal::detect_donated_2table_adagrad_spec(&p_dag).is_some());
        Ok(())
    }

    /// Exercises `execute_donated_2table_adagrad_in_place`, parallel 8-way `mutate_typed_row_scatter_2d_in_place`, and strided `F32` probed updates.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if a valid Adagrad or probed `SparseCore` update unexpectedly fails.
    #[test]
    fn test_execute_donated_2table_adagrad_parallel_scatter_and_probed_strides() -> LibTpuResult<()>
    {
        let spec_no_wrap = DonatedTwoTableAdagradSpec {
            table_rows: 4_096,
            feature_width: 2,
            active_rows: 2,
            lr_scale: -0.1_f32,
            epsilon: 1.0e-6_f32,
            wraps_negative_indices: false,
        };
        let mut tbl = bytemuck::cast_slice::<f32, u8>(&vec![1.0_f32; 4_096 * 2]).to_vec();
        let mut acc = bytemuck::cast_slice::<f32, u8>(&vec![0.0_f32; 4_096 * 2]).to_vec();
        let grads = bytemuck::cast_slice::<f32, u8>(&[1.0_f32, 2.0_f32, 3.0_f32, 4.0_f32]).to_vec();

        // Bounds errors: `eff < 0` (when `!wraps_negative_indices`) and `eff >= rows_i64`.
        let neg_ix = bytemuck::cast_slice::<i32, u8>(&[-1_i32, 0]).to_vec();
        assert!(matches!(
            SimulatedTpuHal::execute_donated_2table_adagrad_in_place(
                &spec_no_wrap,
                &mut tbl,
                &mut acc,
                &neg_ix,
                &grads,
            ),
            Err(LibTpuError::EmbeddingScatterBoundsError(_))
        ));
        let hi_ix = bytemuck::cast_slice::<i32, u8>(&[0_i32, 4_096]).to_vec();
        assert!(matches!(
            SimulatedTpuHal::execute_donated_2table_adagrad_in_place(
                &spec_no_wrap,
                &mut tbl,
                &mut acc,
                &hi_ix,
                &grads,
            ),
            Err(LibTpuError::EmbeddingScatterBoundsError(_))
        ));

        let pos_ix = bytemuck::cast_slice::<i32, u8>(&[0_i32, 1]).to_vec();
        SimulatedTpuHal::execute_donated_2table_adagrad_in_place(
            &spec_no_wrap,
            &mut tbl,
            &mut acc,
            &pos_ix,
            &grads,
        )?;

        let spec_wrap = DonatedTwoTableAdagradSpec {
            wraps_negative_indices: true,
            ..spec_no_wrap
        };
        let mixed_ix = bytemuck::cast_slice::<i32, u8>(&[2_i32, -1]).to_vec();
        SimulatedTpuHal::execute_donated_2table_adagrad_in_place(
            &spec_wrap, &mut tbl, &mut acc, &mixed_ix, &grads,
        )?;
        let last_acc = acc
            .get(4_095 * 8..4_095 * 8 + 4)
            .and_then(|s| <[u8; 4]>::try_from(s).ok())
            .map_or(0.0_f32, f32::from_le_bytes);
        assert!((last_acc - 9.0_f32).abs() <= 1.0e-5_f32);

        // Parallel 8-way `mutate_typed_row_scatter_2d_in_place` (`rows >= 16_384` and `indices.len() * cols >= 262_144`).
        let par_rows = 16_384_usize;
        let par_cols = 256_usize;
        let par_nnz = 1_024_usize;
        let mut par_dst = vec![0_u8; par_rows * par_cols * 4];
        let mut par_indices: Vec<i64> = (0..par_nnz)
            .map(|i| i64::try_from(i * 16).unwrap_or(0))
            .collect();
        if let Some(last_slot) = par_indices.last_mut() {
            *last_slot = 16_385;
        }
        let par_updates = vec![0_u8; par_nnz * par_cols * 4];
        SimulatedTpuHal::mutate_typed_row_scatter_2d_in_place(
            ElementType::F32,
            &mut par_dst,
            &par_indices,
            &par_updates,
            par_rows,
            par_cols,
            true,
            CollectiveReductionOp::Sum,
        );

        // Strided (`col_stride == 2`) and zero-column (`col_start == col_limit`) `F32` probed updates.
        let small_tbl =
            bytemuck::cast_slice::<f32, u8>(&[1.0_f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]);
        let step_f32 = bytemuck::cast_slice::<f32, u8>(&[0.5_f32, 0.5, 0.5, 0.5]);
        let probe_raw = 0_i32.to_le_bytes();
        let strided_attr = SparseCoreEmbeddingUpdateAttr {
            table_rows: 2,
            feature_width: 4,
            scatter_overwrite: false,
            has_probe_gather: true,
            probe_col_start: 0,
            probe_col_limit: 4,
            probe_col_stride: 2,
        };
        let strided_out = SimulatedTpuHal::eval_probed_sparsecore_embedding_update(
            &strided_attr,
            ElementType::F32,
            ElementType::S32,
            small_tbl,
            &[0],
            step_f32,
            &probe_raw,
            CollectiveReductionOp::Sum,
        )?;
        assert_eq!(strided_out.len(), 8);

        let empty_col_attr = SparseCoreEmbeddingUpdateAttr {
            probe_col_start: 2,
            probe_col_limit: 2,
            probe_col_stride: 1,
            ..strided_attr
        };
        let empty_col_out = SimulatedTpuHal::eval_probed_sparsecore_embedding_update(
            &empty_col_attr,
            ElementType::F32,
            ElementType::S32,
            small_tbl,
            &[0],
            step_f32,
            &probe_raw,
            CollectiveReductionOp::Sum,
        )?;
        assert_eq!(empty_col_out.len(), 0);
        Ok(())
    }
}
