//! [`ArchitecturalBitStreamEngine`] executing VLIW `TensorCore` and `SparseCore` bitstreams from HBM.

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

/// Summary metrics produced by [`ArchitecturalBitStreamEngine::execute_from_hbm`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct BitstreamExecutionSummary {
    /// Total simulated hardware cycles elapsed.
    pub cycles_elapsed: u64,
    /// Number of generation-encoded `TensorCore` VLIW bundles decoded and retired.
    pub tc_bundles_retired: u32,
    /// Number of `SparseCore` V2/V3 instructions decoded and retired.
    pub sc_instructions_retired: u32,
    /// Final `TensorCore` 0 program counter byte offset.
    pub final_pc_bytes: u64,
    /// Highest hardware `SyncFlag` signaled during execution.
    pub final_sync_flag: u64,
    /// Total hardware trace records appended to `HBM[0x00E0_0000]`.
    pub trace_records_emitted: u32,
}

/// Execution dispatch target selected by presence of deserialized `CMEM` `.rodata`.
pub(super) enum ExecBackend<'a> {
    /// Structured `.rodata` [`CompiledProgram`] evaluated via [`THREAD_RODATA_CORE_VM`].
    Rodata(&'a CompiledProgram),
    /// Raw binary VLIW / `SparseCore` architectural register state machine.
    ArchitecturalVm(Box<TpuCoreVmState>),
}

/// Cycle-accurate binary bitstream engine decoding real `jfc..iwc` and `SparseCore` V2/V3
/// instructions directly from virtual HBM (`ArchitecturalBitStreamEngine`).
#[derive(Debug, Default)]
pub struct ArchitecturalBitStreamEngine;

impl ArchitecturalBitStreamEngine {
    /// Increments the active hardware profiler session counter so per-bundle `HardwareTraceRingRecord`
    /// entries are serialized into `HBM[0x00E0_0000]`.
    pub fn begin_profiler_session() {
        let _guard = PROFILER_SESSION_LOCK.lock();
        let cur = ACTIVE_PROFILER_SESSIONS.load(Ordering::Relaxed);
        ACTIVE_PROFILER_SESSIONS.store(cur.saturating_add(1), Ordering::Relaxed);
    }

    /// Decrements the active hardware profiler session counter (saturating at `0`).
    pub fn end_profiler_session() {
        let _guard = PROFILER_SESSION_LOCK.lock();
        let cur = ACTIVE_PROFILER_SESSIONS.load(Ordering::Relaxed);
        ACTIVE_PROFILER_SESSIONS.store(cur.saturating_sub(1), Ordering::Relaxed);
    }

    /// Returns the number of currently active hardware profiler sessions.
    #[must_use]
    pub fn active_profiler_sessions() -> u32 {
        ACTIVE_PROFILER_SESSIONS.load(Ordering::Relaxed)
    }

    /// Returns `(entry_count, hits, misses)` telemetry from the global [`DecodedImemProgramCache`].
    #[must_use]
    pub fn program_cache_stats() -> (usize, u64, u64) {
        global_imem_program_cache().lock().stats()
    }

    /// Clears all entries and resets counters in the global [`DecodedImemProgramCache`].
    pub fn clear_program_cache() {
        global_imem_program_cache().lock().clear();
        bump_resident_slot_cache_epoch();
    }

    /// Returns `true` when every instruction in `prog` is strictly elementwise (or a 1-element scalar constant/broadcast) over `elem_count` elements with no cross-element
    ///
    /// dependencies.
    ///
    /// # Arguments
    ///
    /// * `prog` - Candidate [`CompiledProgram`].
    /// * `elem_count` - Full output element count (`>= 1`).
    #[allow(clippy::too_many_lines)]
    pub(super) fn is_pure_periodic_elementwise_program(
        prog: &CompiledProgram,
        elem_count: usize,
    ) -> bool {
        use crate::compiler::TpuOpCode;
        if prog.instruction_bundles.is_empty() || prog.output_shapes.len() != 1 {
            return false;
        }
        prog.instruction_bundles.iter().all(|b| {
            if matches!(
                b.opcode,
                TpuOpCode::OutboundDma
                    | TpuOpCode::WaitDma
                    | TpuOpCode::OptimizationBarrier
                    | TpuOpCode::AfterAll
            ) {
                return true;
            }
            if !b.attrs.extra_output_shapes.is_empty()
                || !b.attrs.sub_computations.is_empty()
                || !b.attrs.reduce_dims.is_empty()
            {
                return false;
            }
            let shapes_ok = b
                .attrs
                .input_shapes
                .iter()
                .chain(b.attrs.output_shape.iter())
                .all(|s| {
                    let c = s.element_count();
                    c == 1 || c == elem_count
                });
            if !shapes_ok {
                return false;
            }
            match b.opcode {
                TpuOpCode::Constant
                | TpuOpCode::Convert
                | TpuOpCode::BitcastConvert
                | TpuOpCode::Reshape
                | TpuOpCode::Identity
                | TpuOpCode::AddF32
                | TpuOpCode::AddS32
                | TpuOpCode::SubF32
                | TpuOpCode::MulF32
                | TpuOpCode::DivF32
                | TpuOpCode::Rem
                | TpuOpCode::MaxF32
                | TpuOpCode::MinF32
                | TpuOpCode::NegF32
                | TpuOpCode::Abs
                | TpuOpCode::ExpF32
                | TpuOpCode::Expm1
                | TpuOpCode::Log
                | TpuOpCode::Log1p
                | TpuOpCode::TanhF32
                | TpuOpCode::Logistic
                | TpuOpCode::Sqrt
                | TpuOpCode::Rsqrt
                | TpuOpCode::Cbrt
                | TpuOpCode::Sine
                | TpuOpCode::Cosine
                | TpuOpCode::Tan
                | TpuOpCode::Floor
                | TpuOpCode::Ceil
                | TpuOpCode::RoundNearestEven
                | TpuOpCode::RoundNearestAfz
                | TpuOpCode::Sign
                | TpuOpCode::IsFinite
                | TpuOpCode::Atan2
                | TpuOpCode::Pow
                | TpuOpCode::Erf
                | TpuOpCode::Erfc
                | TpuOpCode::ErfInv
                | TpuOpCode::Sinh
                | TpuOpCode::Cosh
                | TpuOpCode::Asinh
                | TpuOpCode::Acosh
                | TpuOpCode::Atanh
                | TpuOpCode::Asin
                | TpuOpCode::Acos
                | TpuOpCode::Atan
                | TpuOpCode::NextAfter
                | TpuOpCode::ShiftLeft
                | TpuOpCode::ShiftRightArithmetic
                | TpuOpCode::ShiftRightLogical
                | TpuOpCode::PopulationCount
                | TpuOpCode::CountLeadingZeros
                | TpuOpCode::CompareEq
                | TpuOpCode::CompareLt
                | TpuOpCode::CompareGt
                | TpuOpCode::And
                | TpuOpCode::Or
                | TpuOpCode::XorBytes
                | TpuOpCode::Not
                | TpuOpCode::Select
                | TpuOpCode::Clamp => true,
                TpuOpCode::BroadcastInDim => {
                    b.attrs.broadcast_dims.is_empty()
                        && b.attrs
                            .input_shapes
                            .first()
                            .is_some_and(|s| s.element_count() == 1)
                }
                TpuOpCode::FusedElementwise => b.attrs.fused_dag.as_ref().is_some_and(|dag| {
                    dag.output_elems == elem_count
                        && dag.external_strides.iter().all(|st| {
                            st.mod_len == 1 || (st.repeat_inner == 1 && st.mod_len == elem_count)
                        })
                }),
                _ => false,
            }
        })
    }

    /// Clones `prog` with every `elem_count`-sized tensor shape and fused stride rewritten to 1D `[period]`.
    ///
    /// # Arguments
    ///
    /// * `prog` - Source pure-elementwise [`CompiledProgram`].
    /// * `elem_count` - Full tensor element count being compressed.
    /// * `period` - Fundamental period element count (`1..=4096`).
    pub(super) fn resize_periodic_program(
        prog: &CompiledProgram,
        elem_count: usize,
        period: usize,
    ) -> CompiledProgram {
        let p_i64 = i64::try_from(period).unwrap_or(1);
        let rewrite_shape = |sh: &mut crate::types::Shape| {
            if sh.element_count() == elem_count {
                sh.dims = vec![p_i64];
                sh.dynamic_dims = vec![false];
                sh.layout =
                    crate::types::MemoryLayout::default_tpu_tiled_for_type(1, sh.element_type);
            }
        };
        let mut mini = prog.clone();
        mini.instruction_bundles.retain(|b| {
            !matches!(
                b.opcode,
                crate::compiler::TpuOpCode::OutboundDma
                    | crate::compiler::TpuOpCode::WaitDma
                    | crate::compiler::TpuOpCode::OptimizationBarrier
                    | crate::compiler::TpuOpCode::AfterAll
            )
        });
        for sh in &mut mini.parameter_shapes {
            rewrite_shape(sh);
        }
        for sh in &mut mini.output_shapes {
            rewrite_shape(sh);
        }
        for b in &mut mini.instruction_bundles {
            for sh in &mut b.attrs.input_shapes {
                rewrite_shape(sh);
            }
            if let Some(ref mut out_sh) = b.attrs.output_shape {
                rewrite_shape(out_sh);
            }
            if let Some(ref mut dag) = b.attrs.fused_dag {
                dag.output_elems = period;
                for st in &mut dag.external_strides {
                    if st.repeat_inner == 1 && st.mod_len == elem_count {
                        st.mod_len = period;
                    } else if st.mod_len == 1 && st.repeat_inner == elem_count {
                        st.repeat_inner = period;
                    }
                }
            }
        }
        mini
    }

    /// Decodes a positive integer divisor in `1..=4096` from raw 32-bit scalar bytes.
    ///
    /// # Arguments
    ///
    /// * `et` - Scalar [`ElementType`] (`S32`, `U32`, or `F32`).
    /// * `raw` - Raw little-endian scalar bytes (`>= 4` bytes).
    pub(super) fn decode_positive_divisor_scalar(et: ElementType, raw: &[u8]) -> Option<usize> {
        let &b4 = raw.first_chunk::<4>()?;
        if matches!(et, ElementType::S32 | ElementType::U32) {
            return usize::try_from(i32::from_le_bytes(b4))
                .ok()
                .filter(|&d| (1..=4096).contains(&d));
        }
        if et == ElementType::F32 {
            let fv = f32::from_le_bytes(b4);
            if fv.is_finite() && (1.0..=4096.0).contains(&fv) && fv.fract() == 0.0 {
                #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                let d = fv as usize;
                return Some(d);
            }
        }
        None
    }

    /// Traces `slot` backwards through scalar broadcast/convert/select-guard bundles (or a 1-element
    /// scalar parameter slot) to a positive integer divisor in `1..=4096`.
    ///
    /// # Arguments
    ///
    /// * `prog` - Enclosing [`CompiledProgram`].
    /// * `slot` - Starting RHS divisor register slot.
    /// * `scalar_params` - Raw bytes for each parameter slot (`empty` for the periodic tensor slot).
    pub(super) fn trace_positive_constant_divisor(
        prog: &CompiledProgram,
        mut slot: usize,
        scalar_params: &[Vec<u8>],
    ) -> Option<usize> {
        use crate::compiler::TpuOpCode;
        for _ in 0..8_usize {
            if slot < prog.parameter_shapes.len()
                && let (Some(sh), Some(raw)) =
                    (prog.parameter_shapes.get(slot), scalar_params.get(slot))
                && sh.element_count() == 1
                && !raw.is_empty()
            {
                return Self::decode_positive_divisor_scalar(sh.element_type, raw);
            }
            let b = prog.instruction_bundles.iter().find(|cand| {
                !matches!(
                    cand.opcode,
                    TpuOpCode::OutboundDma
                        | TpuOpCode::WaitDma
                        | TpuOpCode::OptimizationBarrier
                        | TpuOpCode::AfterAll
                ) && cand.output_slot == slot
            })?;
            match b.opcode {
                TpuOpCode::BroadcastInDim | TpuOpCode::Convert | TpuOpCode::Identity => {
                    slot = *b.operand_slots.first()?;
                }
                TpuOpCode::Select if b.operand_slots.len() == 3 => {
                    slot = *b.operand_slots.get(2)?;
                }
                TpuOpCode::Constant => {
                    let et = b
                        .attrs
                        .output_shape
                        .as_ref()
                        .map_or(ElementType::S32, |s| s.element_type);
                    return Self::decode_positive_divisor_scalar(et, &b.attrs.constant_bytes);
                }
                _ => return None,
            }
        }
        None
    }

    /// Extracts a positive integer modulus `1..=4096` when `prog` computes `param[periodic_slot] % d`
    /// followed only by elementwise post-processing.
    ///
    /// # Arguments
    ///
    /// * `prog` - Candidate [`CompiledProgram`].
    /// * `periodic_slot` - Parameter index holding the unreduced `Iota` [`PeriodicHbmSlab`].
    /// * `scalar_params` - Raw bytes for 1-element scalar parameter slots.
    pub(super) fn extract_positive_rem_divisor(
        prog: &CompiledProgram,
        periodic_slot: usize,
        scalar_params: &[Vec<u8>],
    ) -> Option<usize> {
        use crate::compiler::{FusedOperandSource, TpuOpCode};
        for b in &prog.instruction_bundles {
            if b.opcode == TpuOpCode::Rem && b.operand_slots.first() == Some(&periodic_slot) {
                let rhs_slot = *b.operand_slots.get(1)?;
                return Self::trace_positive_constant_divisor(prog, rhs_slot, scalar_params);
            }
            if b.opcode == TpuOpCode::FusedElementwise
                && let Some(ref dag) = b.attrs.fused_dag
            {
                for micro in &dag.ops {
                    if micro.opcode == TpuOpCode::Rem
                        && let FusedOperandSource::ExternalInput(ext0) = micro.src0
                        && b.operand_slots.get(usize::from(ext0)) == Some(&periodic_slot)
                    {
                        match micro.src1 {
                            FusedOperandSource::InlineConstF32(bits) => {
                                let fv = f32::from_bits(bits);
                                if fv.is_finite()
                                    && (1.0..=4096.0).contains(&fv)
                                    && fv.fract() == 0.0
                                {
                                    #[allow(
                                        clippy::cast_possible_truncation,
                                        clippy::cast_sign_loss
                                    )]
                                    let d = fv as usize;
                                    return Some(d);
                                }
                            }
                            FusedOperandSource::ExternalInput(ext1) => {
                                let rhs_slot = *b.operand_slots.get(usize::from(ext1))?;
                                return Self::trace_positive_constant_divisor(
                                    prog,
                                    rhs_slot,
                                    scalar_params,
                                );
                            }
                            FusedOperandSource::LocalReg(_) => {}
                        }
                    }
                }
            }
        }
        None
    }

    /// Evaluates or advances a deferred [`PeriodicHbmSlab`] initialization pipeline (`>= 16 MiB`)
    /// without allocating intermediate full-size DRAM slabs.
    ///
    /// # Arguments
    ///
    /// * `hbm` - Shared [`SparseHbmStore`].
    /// * `rodata_prog` - Active `.rodata` [`CompiledProgram`].
    /// * `inputs` - `(input_hbm_addr, input_byte_len)` parameter extents.
    /// * `outputs` - `(output_hbm_addr, output_byte_len)` output extents.
    #[allow(clippy::too_many_lines)]
    pub(super) fn try_step_periodic_hbm_slab(
        hbm: &Arc<Mutex<SparseHbmStore>>,
        rodata_prog: &CompiledProgram,
        inputs: &[(u64, usize)],
        outputs: &[(u64, usize)],
    ) -> bool {
        use crate::compiler::TpuOpCode;
        let &[(out_addr, out_len)] = outputs else {
            return false;
        };
        let [out_sh] = rodata_prog.output_shapes.as_slice() else {
            return false;
        };
        let page_mask = (HBM_PAGE_BYTES as u64) - 1;
        if out_addr == 0
            || out_len < MIN_PERIODIC_SLAB_BYTES
            || (out_addr & page_mask) != 0
            || (out_len & (HBM_PAGE_BYTES - 1)) != 0
        {
            return false;
        }
        let out_elem_bytes = out_sh.element_type.byte_size();
        let elem_count = out_sh.element_count();
        if !matches!(out_elem_bytes, 1 | 2 | 4)
            || elem_count == 0
            || elem_count.saturating_mul(out_elem_bytes) != out_len
        {
            return false;
        }

        if inputs.is_empty() {
            let mut compute_iter = rodata_prog.instruction_bundles.iter().filter(|b| {
                !matches!(
                    b.opcode,
                    TpuOpCode::OutboundDma
                        | TpuOpCode::WaitDma
                        | TpuOpCode::OptimizationBarrier
                        | TpuOpCode::AfterAll
                )
            });
            if let (Some(b), None) = (compute_iter.next(), compute_iter.next())
                && b.opcode == TpuOpCode::Iota
                && matches!(
                    out_sh.element_type,
                    ElementType::S32 | ElementType::U32 | ElementType::F32
                )
                && i32::try_from(elem_count).is_ok()
            {
                let axis = b.attrs.iota_dim.min(out_sh.rank().saturating_sub(1));
                let axis_len = out_sh
                    .dims
                    .get(axis)
                    .and_then(|&d| usize::try_from(d).ok())
                    .unwrap_or(elem_count)
                    .max(1);
                let inner_stride = out_sh
                    .dims
                    .get(axis.saturating_add(1)..)
                    .unwrap_or(&[])
                    .iter()
                    .fold(1_usize, |acc, &d| {
                        acc.saturating_mul(usize::try_from(d).unwrap_or(1).max(1))
                    });
                if inner_stride == 1 && axis_len >= elem_count {
                    hbm.lock().insert_periodic_slab(
                        out_addr,
                        PeriodicHbmSlab {
                            elem_count,
                            elem_bytes: 4,
                            period_elems: 0,
                            root_is_f32: out_sh.element_type == ElementType::F32,
                            period_bytes: Vec::new(),
                        },
                    );
                    return true;
                }
            }
            if Self::is_pure_periodic_elementwise_program(rodata_prog, elem_count) {
                let mini = Self::resize_periodic_program(rodata_prog, elem_count, 1);
                let tile = THREAD_RODATA_CORE_VM.with(|cell| {
                    cell.borrow_mut()
                        .execute_compiled_program_borrowed_slices(&mini, &[], 1)
                        .ok()
                        .and_then(|mut outs| outs.pop())
                        .unwrap_or_default()
                });
                if tile.len() == out_elem_bytes {
                    let next_slab = PeriodicHbmSlab {
                        elem_count,
                        elem_bytes: out_elem_bytes,
                        period_elems: 1,
                        root_is_f32: false,
                        period_bytes: tile,
                    };
                    if out_elem_bytes <= 2 {
                        let mat = next_slab.materialize_vec();
                        hbm.lock().write_owned_bytes(out_addr, mat);
                    } else {
                        hbm.lock().insert_periodic_slab(out_addr, next_slab);
                    }
                    return true;
                }
            }
            return false;
        }

        if inputs.len() > 8 || inputs.len() != rodata_prog.parameter_shapes.len() {
            return false;
        }
        if !Self::is_pure_periodic_elementwise_program(rodata_prog, elem_count) {
            return false;
        }
        let mut periodic_slot_opt: Option<(usize, PeriodicHbmSlab)> = None;
        let mut scalar_params: Vec<Vec<u8>> = Vec::with_capacity(inputs.len());
        {
            let guard = hbm.lock();
            for (p_idx, (&(in_addr, in_len), p_sh)) in
                inputs.iter().zip(&rodata_prog.parameter_shapes).enumerate()
            {
                let p_elems = p_sh.element_count();
                if p_elems == elem_count {
                    if periodic_slot_opt.is_some() {
                        return false;
                    }
                    let Some(ps) = guard
                        .periodic_slabs
                        .get(&in_addr)
                        .filter(|ps| ps.byte_len() == in_len && ps.elem_count == elem_count)
                        .cloned()
                    else {
                        return false;
                    };
                    periodic_slot_opt = Some((p_idx, ps));
                    scalar_params.push(Vec::new());
                } else if p_elems == 1 && in_addr != 0 && (1..=16).contains(&in_len) {
                    let mut s_buf = vec![0_u8; in_len];
                    guard.read_into(in_addr, &mut s_buf);
                    scalar_params.push(s_buf);
                } else {
                    return false;
                }
            }
            drop(guard);
        }
        let Some((periodic_slot, in_slab)) = periodic_slot_opt else {
            return false;
        };

        let (period, seed_bytes) = if in_slab.period_elems == 0 {
            if in_slab.root_is_f32 && elem_count > 16_777_216 {
                return false;
            }
            let Some(d) =
                Self::extract_positive_rem_divisor(rodata_prog, periodic_slot, &scalar_params)
            else {
                return false;
            };
            let mut seed = Vec::with_capacity(d * 4);
            for i in 0..d {
                if in_slab.root_is_f32 {
                    #[allow(clippy::cast_precision_loss)]
                    let fv = i as f32;
                    seed.extend_from_slice(&fv.to_le_bytes());
                } else {
                    let iv = i32::try_from(i).unwrap_or(0);
                    seed.extend_from_slice(&iv.to_le_bytes());
                }
            }
            (d, seed)
        } else {
            (in_slab.period_elems, in_slab.period_bytes)
        };

        let mini = Self::resize_periodic_program(rodata_prog, elem_count, period);
        let mut mini_slices: smallvec::SmallVec<[&[u8]; 8]> =
            smallvec::SmallVec::with_capacity(inputs.len());
        for (p_idx, s_raw) in scalar_params.iter().enumerate() {
            if p_idx == periodic_slot {
                mini_slices.push(seed_bytes.as_slice());
            } else {
                mini_slices.push(s_raw.as_slice());
            }
        }
        let new_tile = THREAD_RODATA_CORE_VM.with(|cell| {
            cell.borrow_mut()
                .execute_compiled_program_borrowed_slices(&mini, &mini_slices, 1)
                .ok()
                .and_then(|mut outs| outs.pop())
                .unwrap_or_default()
        });
        if new_tile.len() == period.saturating_mul(out_elem_bytes) {
            let next_slab = PeriodicHbmSlab {
                elem_count,
                elem_bytes: out_elem_bytes,
                period_elems: period,
                root_is_f32: false,
                period_bytes: new_tile,
            };
            if out_elem_bytes <= 2 {
                let mat = next_slab.materialize_vec();
                hbm.lock().write_owned_bytes(out_addr, mat);
            } else {
                hbm.lock().insert_periodic_slab(out_addr, next_slab);
            }
            return true;
        }
        false
    }

    /// Attempts zero-copy execution of `rodata_prog` by borrowing contiguous huge-slab inputs directly from `hbm` (`SparseHbmStore::contiguous_slice`),
    ///
    /// avoiding `64 MiB`–`1.07 GiB` per-step input copies for `SparseCoreEmbeddingUpdateFused` and `SlicedDiagonalDot`.
    ///
    /// # Arguments
    ///
    /// * `hbm` - Shared [`SparseHbmStore`].
    /// * `rodata_prog` - Compiled program containing fused `SparseCore` or sliced-dot ops.
    /// * `inputs` - `(input_hbm_addr, input_byte_len)` parameter extents.
    /// * `outputs` - `(output_hbm_addr, output_byte_len)` output extents (detecting in-place donated HBM slabs).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if the fused kernel reports a bounds or runtime error (e.g.,
    /// [`LibTpuError::EmbeddingScatterBoundsError`]).
    #[allow(clippy::type_complexity)]
    #[allow(clippy::too_many_lines)]
    pub(super) fn try_execute_rodata_borrowed_slices(
        hbm: &Arc<Mutex<SparseHbmStore>>,
        rodata_prog: &CompiledProgram,
        inputs: &[(u64, usize)],
        outputs: &[(u64, usize)],
    ) -> LibTpuResult<Option<(Vec<Vec<u8>>, Vec<bool>)>> {
        let num_outputs = outputs.len();
        if let Some(fast_donated) = Self::try_execute_donated_dual_table_adagrad_in_place(
            hbm,
            rodata_prog,
            inputs,
            outputs,
        )? {
            return Ok(Some(fast_donated));
        }
        let mut owned_fallbacks: Vec<Vec<u8>> = (0..inputs.len()).map(|_| Vec::new()).collect();
        let mut donated_param_to_out: Vec<Option<usize>> = vec![None; inputs.len()];
        let hbm_guard = hbm.lock();
        for (idx, &(addr, len)) in inputs.iter().enumerate() {
            if addr == 0 || len == 0 {
                continue;
            }
            if hbm_guard.contiguous_slice(addr, len).is_some() {
                let matched_out = outputs
                    .iter()
                    .position(|&(out_addr, out_len)| out_addr == addr && out_len == len);
                if let Some(out_idx) = matched_out
                    && inputs
                        .iter()
                        .enumerate()
                        .all(|(other, &(oa, _))| other == idx || oa != addr)
                    && outputs
                        .iter()
                        .enumerate()
                        .all(|(other, &(oa, _))| other == out_idx || oa != addr)
                {
                    donated_param_to_out
                        .get_mut(idx)
                        .into_iter()
                        .for_each(|slot| *slot = Some(out_idx));
                }
            } else {
                if len > 4 * 1024 * 1024 {
                    drop(hbm_guard);
                    return Ok(None);
                }
                owned_fallbacks.get_mut(idx).into_iter().for_each(|buf| {
                    buf.resize(len, 0_u8);
                    hbm_guard.read_into(addr, buf);
                });
            }
        }
        let mut slice_refs: Vec<&[u8]> = Vec::with_capacity(inputs.len());
        for (idx, &(addr, raw_len)) in inputs.iter().enumerate() {
            let len = rodata_prog.parameter_shapes.get(idx).map_or(raw_len, |s| {
                let unpadded = s.unpadded_byte_size().0;
                if unpadded > 0 {
                    unpadded.min(raw_len)
                } else {
                    raw_len
                }
            });
            if addr == 0 || len == 0 {
                slice_refs.push(&[]);
            } else if let Some(sl) = hbm_guard.contiguous_slice(addr, len) {
                slice_refs.push(sl);
            } else {
                slice_refs.push(
                    owned_fallbacks
                        .get(idx)
                        .and_then(|v| v.get(..len.min(v.len())))
                        .unwrap_or(&[]),
                );
            }
        }
        let (outs, pending_in_place) = THREAD_RODATA_CORE_VM.with(|cell| {
            cell.borrow_mut()
                .execute_compiled_program_borrowed_slices_with_donations(
                    rodata_prog,
                    &slice_refs,
                    num_outputs,
                    &donated_param_to_out,
                )
        })?;
        drop(slice_refs);
        drop(hbm_guard);

        let mut mutated_in_place_mask = vec![false; num_outputs];
        if !pending_in_place.is_empty() {
            let mut hbm_write = hbm.lock();
            for mut_op in &pending_in_place {
                inputs
                    .get(mut_op.donated_input_param_index)
                    .and_then(|&(addr, len)| hbm_write.contiguous_slice_mut(addr, len))
                    .into_iter()
                    .for_each(|dst_sl| {
                        SimulatedTpuHal::apply_validated_sparsecore_update_in_place(
                            &mut_op.attr,
                            mut_op.elem_type,
                            dst_sl,
                            &mut_op.validated_ids,
                            &mut_op.step_bytes,
                            mut_op.reduce_op,
                        );
                        mutated_in_place_mask
                            .get_mut(mut_op.donated_output_index)
                            .into_iter()
                            .for_each(|m| *m = true);
                    });
            }
        }
        Ok(Some((outs, mutated_in_place_mask)))
    }

    /// Fetches, decodes, and executes the relocated binary VLIW bitstream at `HBM[imem_iova]` (plus optional `.rodata` CMEM descriptors at `HBM[0x00A0_0000]` and `SparseCore`
    ///
    /// V2/V3 stream at `HBM[0x00C0_0000]`) directly over `hbm`.
    ///
    /// # Arguments
    ///
    /// * `generation` - Target [`TpuGeneration`].
    /// * `device_id` - Executing [`DeviceId`].
    /// * `hbm` - Shared [`SparseHbmStore`].
    /// * `fabric` - Optional [`VirtualIciTorusFabric`] for cross-chip collectives.
    /// * `imem_iova` - Physical HBM base address of the binary VLIW bitstream (`0x0080_0000`).
    /// * `imem_byte_len` - Byte length of the binary VLIW bitstream.
    /// * `cmem_byte_len` - Optional byte length of the CMEM `.rodata` descriptor segment at `0x00A0_0000`.
    /// * `sc_imem_byte_len` - Optional byte length of the `SparseCore` V2/V3 bitstream at `0x00C0_0000`.
    /// * `inputs` - Slice of `(input_hbm_addr, input_byte_len)` pairs read from BAR2.
    /// * `outputs` - Slice of `(output_hbm_addr, output_byte_len)` pairs read from BAR2.
    /// * `base_cycle` - Starting hardware cycle counter.
    /// * `trace_cursor` - Current write index in the HBM trace ring (`0..1024`).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if binary VLIW or `SparseCore` `HighwayHash64` / header decoding fails.
    #[allow(clippy::too_many_arguments)]
    pub fn execute_from_hbm(
        generation: TpuGeneration,
        device_id: DeviceId,
        hbm: &Arc<Mutex<SparseHbmStore>>,
        fabric: Option<&VirtualIciTorusFabric>,
        imem_iova: u64,
        imem_byte_len: usize,
        cmem_byte_len: usize,
        sc_imem_byte_len: usize,
        inputs: &[(u64, usize)],
        outputs: &[(u64, usize)],
        base_cycle: u64,
        trace_cursor: &mut u32,
    ) -> LibTpuResult<BitstreamExecutionSummary> {
        Self::execute_from_hbm_with_cached_outputs(
            generation,
            device_id,
            hbm,
            fabric,
            imem_iova,
            imem_byte_len,
            cmem_byte_len,
            sc_imem_byte_len,
            inputs,
            outputs,
            base_cycle,
            trace_cursor,
            0,
        )
        .map(|(summary, _)| summary)
    }

    /// Executes an HBM-resident VLIW + `SparseCore` bitstream and optionally captures output byte vectors (`<= max_cached_bytes`) inline before recycling scratch buffers so
    ///
    /// immediate host readouts (`PJRT_Buffer_ToHostBuffer`) bypass follow-up `D2H` page-table round-trips.
    ///
    /// # Arguments
    ///
    /// * `generation` - Target [`TpuGeneration`].
    /// * `device_id` - Executing [`DeviceId`].
    /// * `hbm` - Shared [`SparseHbmStore`].
    /// * `fabric` - Optional [`VirtualIciTorusFabric`] for cross-chip collectives.
    /// * `imem_iova` - Physical HBM base address of the binary VLIW bitstream (`0x0080_0000`).
    /// * `imem_byte_len` - Byte length of the binary VLIW bitstream.
    /// * `cmem_byte_len` - Optional byte length of the CMEM `.rodata` descriptor segment at `0x00A0_0000`.
    /// * `sc_imem_byte_len` - Optional byte length of the `SparseCore` V2/V3 bitstream at `0x00C0_0000`.
    /// * `inputs` - Slice of `(input_hbm_addr, input_byte_len)` pairs read from BAR2.
    /// * `outputs` - Slice of `(output_hbm_addr, output_byte_len)` pairs read from BAR2.
    /// * `base_cycle` - Starting hardware cycle counter.
    /// * `trace_cursor` - Current write index in the HBM trace ring (`0..1024`).
    /// * `max_cached_bytes` - Maximum byte size per output eligible for inline host caching (`0` disables caching).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if binary VLIW or `SparseCore` `HighwayHash64` / header decoding fails.
    #[allow(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        clippy::cast_possible_truncation
    )]
    pub fn execute_from_hbm_with_cached_outputs(
        generation: TpuGeneration,
        device_id: DeviceId,
        hbm: &Arc<Mutex<SparseHbmStore>>,
        fabric: Option<&VirtualIciTorusFabric>,
        imem_iova: u64,
        imem_byte_len: usize,
        cmem_byte_len: usize,
        sc_imem_byte_len: usize,
        inputs: &[(u64, usize)],
        outputs: &[(u64, usize)],
        base_cycle: u64,
        trace_cursor: &mut u32,
        max_cached_bytes: usize,
    ) -> LibTpuResult<(BitstreamExecutionSummary, Option<CachedProgramOutputs>)> {
        // 1. Fast O(1) resident-slot lookup (`imem_iova > HBM_IMEM_TENSORCORE_BASE`) or HBM content fingerprint
        /// Direct-mapped TLS slot key/value pair for `RESIDENT_SLOT_TLS`.
        type ResidentSlotTlsEntry = ((u8, u64, usize, u64), Option<Arc<DecodedImemCacheEntry>>);
        std::thread_local! {
            /// Direct-mapped 4-slot TLS cache mapping `(generation_code, imem_iova, imem_byte_len, slot_epoch)` -> `Arc<DecodedImemCacheEntry>`.
            static RESIDENT_SLOT_TLS: std::cell::RefCell<[ResidentSlotTlsEntry; 4]> =
                const { std::cell::RefCell::new([((0, 0, 0, 0), None), ((0, 0, 0, 0), None), ((0, 0, 0, 0), None), ((0, 0, 0, 0), None)]) };
        }
        let bundle_width = generation_bundle_byte_width(generation);
        let hw_chunk_width = crate::compiler::isa::DeepseaIsaFamily::from_generation(generation)
            .hbm_chunk_byte_width();
        if imem_byte_len == 0
            || ((imem_byte_len % bundle_width) != 0 && (imem_byte_len % hw_chunk_width) != 0)
        {
            return Err(LibTpuError::VliwIsaCodecError {
                generation_code: "imem_fetch",
                bundle_offset: 0,
                reason: format!(
                    "HBM IMEM byte length {imem_byte_len} is not a positive multiple of {bundle_width} or {hw_chunk_width}"
                ),
            });
        }
        let slot_fast_hit = (imem_iova > HBM_IMEM_TENSORCORE_BASE)
            .then(|| {
                let slot_epoch = current_resident_slot_cache_epoch();
                let tls_key = (generation as u8, imem_iova, imem_byte_len, slot_epoch);
                let tls_idx = usize::try_from((imem_iova >> 12) & 3).unwrap_or(0);
                RESIDENT_SLOT_TLS.with(|cell| {
                    if let Some((k, Some(hit))) = cell.borrow().get(tls_idx)
                        && *k == tls_key
                        && hit.bundles.len().saturating_mul(bundle_width) > 0
                    {
                        return Some(Arc::clone(hit));
                    }
                    let fetched = global_resident_imem_slot_cache()
                        .lock()
                        .get(&(generation as u8, imem_iova))
                        .cloned();
                    if let Some(ref arc) = fetched {
                        for entry in cell.borrow_mut().iter_mut().skip(tls_idx).take(1) {
                            *entry = (tls_key, Some(Arc::clone(arc)));
                        }
                    }
                    fetched
                })
            })
            .flatten();
        let used_resident_slot_fast_hit = slot_fast_hit.is_some();
        let decoded_entry = if let Some(slot_hit) = slot_fast_hit {
            slot_hit
        } else {
            let content_hash64 =
                hbm.lock()
                    .imem_cmem_content_hash64(imem_iova, imem_byte_len, cmem_byte_len);
            let cache_key = DecodedImemCacheKey {
                imem_iova,
                imem_byte_len,
                cmem_byte_len,
                generation_code: generation as u8,
                content_hash64,
            };
            let cached_opt = global_imem_program_cache().lock().get(&cache_key);
            if let Some(hit) = cached_opt {
                hit
            } else {
                let (raw_imem, cmem_blob) = {
                    let hbm_guard = hbm.lock();
                    let im = hbm_guard.read_bytes(imem_iova, imem_byte_len);
                    let cm = if cmem_byte_len > 0 {
                        hbm_guard.read_bytes(HBM_CMEM_RODATA_BASE, cmem_byte_len)
                    } else {
                        Vec::new()
                    };
                    (im, cm)
                };
                let bundles: Vec<LloBundle> =
                    crate::compiler::isa::decode_hardware_or_legacy_imem_for_generation(
                        generation, &raw_imem,
                    )
                    .map_err(|e| LibTpuError::VliwIsaCodecError {
                        generation_code: "imem_decode",
                        bundle_offset: 0,
                        reason: e.to_string(),
                    })?;
                let mut cmem_output_slots: Vec<u8> = Vec::new();
                let rodata_prog = if cmem_byte_len > 0 {
                    let pre_hit = global_precompiled_cmem_cache()
                        .lock()
                        .get(&compute_cmem_rodata_key(&cmem_blob))
                        .cloned();
                    if let Some(arc_prog) = pre_hit {
                        for &slot in &arc_prog.output_slots {
                            cmem_output_slots.push((slot & 255) as u8);
                        }
                        Some(arc_prog)
                    } else if let Ok(prog) = CompiledProgram::deserialize(&cmem_blob) {
                        for &slot in &prog.output_slots {
                            cmem_output_slots.push((slot & 255) as u8);
                        }
                        Some(Arc::new(prog))
                    } else {
                        None
                    }
                } else {
                    None
                };
                let mut precomputed_bundle_cycles = 0_u64;
                let mut precomputed_max_sync_flag = 1_u64;
                for b in &bundles {
                    let unit_c: u64 = if b.matrix_slots.iter().any(|m| m.opcode != 0) {
                        8
                    } else if b.vector_slots.iter().any(|v| v.opcode != 0) {
                        2
                    } else {
                        1
                    };
                    precomputed_bundle_cycles = precomputed_bundle_cycles
                        .saturating_add(unit_c + u64::from(b.stall_cycles));
                    if b.dma_slot.sync_flag_id != 0 {
                        precomputed_max_sync_flag =
                            precomputed_max_sync_flag.max(u64::from(b.dma_slot.sync_flag_id));
                    }
                }
                let preindexed_control_subprograms = rodata_prog.as_ref().map_or(0, |p| {
                    count_preindexed_control_branches(&p.instruction_bundles)
                });
                let entry = Arc::new(DecodedImemCacheEntry {
                    bundles,
                    rodata_prog,
                    cmem_output_slots,
                    precomputed_bundle_cycles,
                    precomputed_max_sync_flag,
                    preindexed_control_subprograms,
                });
                global_imem_program_cache()
                    .lock()
                    .insert(cache_key, Arc::clone(&entry));
                entry
            }
        };

        let bundles = &decoded_entry.bundles;
        let record_trace_ring = Self::active_profiler_sessions() > 0;

        // 2. Stage input HBM slices into pooled `TypedRegisterSlot`s (when `.rodata` is active) or architectural VREG tiles
        let mut exec_backend = decoded_entry.rodata_prog.as_deref().map_or_else(
            || ExecBackend::ArchitecturalVm(Box::default()),
            ExecBackend::Rodata,
        );
        let mut precomputed_zero_copy_outs: Option<(Vec<Vec<u8>>, Vec<bool>)> = None;
        let mut typed_rodata_inputs: Vec<TypedRegisterSlot> = match exec_backend {
            ExecBackend::Rodata(_) => Vec::with_capacity(inputs.len()),
            ExecBackend::ArchitecturalVm(_) => Vec::new(),
        };
        match exec_backend {
            ExecBackend::Rodata(rodata_prog) => {
                if !record_trace_ring
                    && sc_imem_byte_len == 0
                    && Self::try_execute_donated_dual_table_adagrad_in_place(
                        hbm,
                        rodata_prog,
                        inputs,
                        outputs,
                    )?
                    .is_some()
                {
                    record_host_vm_bundle_executions(
                        u64::try_from(bundles.len().max(1)).unwrap_or(1),
                    );
                    let cycles = decoded_entry.precomputed_bundle_cycles;
                    return Ok((
                        BitstreamExecutionSummary {
                            cycles_elapsed: cycles,
                            tc_bundles_retired: u32::try_from(bundles.len()).unwrap_or(0),
                            sc_instructions_retired: 0,
                            final_pc_bytes: imem_byte_len as u64,
                            final_sync_flag: decoded_entry.precomputed_max_sync_flag,
                            trace_records_emitted: 0,
                        },
                        None,
                    ));
                }
                if !record_trace_ring
                    && sc_imem_byte_len == 0
                    && Self::try_step_periodic_hbm_slab(hbm, rodata_prog, inputs, outputs)
                {
                    record_host_vm_bundle_executions(
                        u64::try_from(bundles.len().max(1)).unwrap_or(1),
                    );
                    let cycles = decoded_entry.precomputed_bundle_cycles;
                    return Ok((
                        BitstreamExecutionSummary {
                            cycles_elapsed: cycles,
                            tc_bundles_retired: u32::try_from(bundles.len()).unwrap_or(0),
                            sc_instructions_retired: 0,
                            final_pc_bytes: imem_byte_len as u64,
                            final_sync_flag: decoded_entry.precomputed_max_sync_flag,
                            trace_records_emitted: 0,
                        },
                        None,
                    ));
                }
                hbm.lock().materialize_periodic_inputs(inputs);
                let max_in_bytes = inputs.iter().map(|&(_, len)| len).max().unwrap_or(0);
                let can_borrow_zero_copy =
                    TpuCoreVmState::prefers_borrowed_slice_execution(rodata_prog, max_in_bytes);
                if can_borrow_zero_copy {
                    precomputed_zero_copy_outs = Self::try_execute_rodata_borrowed_slices(
                        hbm,
                        rodata_prog,
                        inputs,
                        outputs,
                    )?;
                }
                if precomputed_zero_copy_outs.is_none() {
                    ExecutionScratchPool::with_thread_local(|pool| {
                        let hbm_guard = hbm.lock();
                        for (slot_idx, &(addr, raw_len)) in inputs.iter().enumerate() {
                            let len =
                                rodata_prog
                                    .parameter_shapes
                                    .get(slot_idx)
                                    .map_or(raw_len, |s| {
                                        let unpadded = s.unpadded_byte_size().0;
                                        if unpadded > 0 {
                                            unpadded.min(raw_len)
                                        } else {
                                            raw_len
                                        }
                                    });
                            if addr != 0 && len > 0 {
                                let is_f32_param = (len % 4) == 0
                                    && rodata_prog
                                        .parameter_shapes
                                        .get(slot_idx)
                                        .is_some_and(|s| s.element_type == ElementType::F32);
                                if is_f32_param {
                                    let n = len / 4;
                                    let mut f32_buf = pool.take_zeroed_f32(n);
                                    hbm_guard.read_into(
                                        addr,
                                        bytemuck::cast_slice_mut::<f32, u8>(&mut f32_buf),
                                    );
                                    typed_rodata_inputs.push(TypedRegisterSlot::F32(f32_buf));
                                } else {
                                    let mut byte_buf = pool.take_zeroed_bytes(len);
                                    hbm_guard.read_into(addr, &mut byte_buf);
                                    typed_rodata_inputs.push(TypedRegisterSlot::Bytes(byte_buf));
                                }
                            } else {
                                typed_rodata_inputs.push(TypedRegisterSlot::Bytes(Vec::new()));
                            }
                        }
                        drop(hbm_guard);
                    });
                }
            }
            ExecBackend::ArchitecturalVm(ref mut vm) => {
                let hbm_guard = hbm.lock();
                for (slot_idx, &(addr, len)) in inputs.iter().enumerate() {
                    if addr != 0 && len > 0 {
                        let bytes = hbm_guard.read_bytes(addr, len);
                        let v_idx = (slot_idx & 255) as u8;
                        vm.vreg_tiles.insert(v_idx, bytes.clone());
                        vm.vmem_allocations.insert((slot_idx as u64) * 256, bytes);
                    }
                }
                drop(hbm_guard);
            }
        }

        // 3. Step every decoded LloBundle on the architectural functional units (S0/S1, V0/V1, MXU0..3, XLU0..1, DMA)
        let mut cur_cycle = base_cycle;
        let mut max_sync_flag = 1_u64;
        let mut trace_emitted = 0_u32;
        let mut last_written_dst_vreg = 0_u8;
        let mut pending_trace_writes: smallvec::SmallVec<[(u64, [u8; 32]); 16]> =
            smallvec::SmallVec::new();

        match exec_backend {
            ExecBackend::Rodata(_) => {
                cur_cycle = cur_cycle.saturating_add(decoded_entry.precomputed_bundle_cycles);
                max_sync_flag = decoded_entry.precomputed_max_sync_flag;
                if record_trace_ring {
                    let rec = HardwareTraceRingRecord {
                        start_cycle: base_cycle,
                        duration_cycles: u32::try_from(
                            decoded_entry.precomputed_bundle_cycles.max(1),
                        )
                        .unwrap_or(1),
                        pc_offset: 0,
                        flops_retired: 1024,
                        hbm_bytes_transferred: 4096,
                        unit_tag: 1,
                    };
                    let ring_off =
                        HBM_XPLANE_TRACE_RING_BASE + u64::from(*trace_cursor & 1023) * 32;
                    pending_trace_writes.push((ring_off, rec.to_le_bytes()));
                    *trace_cursor = trace_cursor.wrapping_add(1);
                    trace_emitted += 1;
                }
            }
            ExecBackend::ArchitecturalVm(ref mut vm) => {
                for (b_idx, bundle) in bundles.iter().enumerate() {
                    let step_start = cur_cycle;
                    let stall = u64::from(bundle.stall_cycles);
                    let [m0, m1, ..] = &bundle.matrix_slots;
                    let [v0, v1] = &bundle.vector_slots;
                    let [x0, _x1] = &bundle.xlu_slots;
                    let mxu_active = (m0.opcode != 0) || (m1.opcode != 0);
                    let vec_active = (v0.opcode != 0) || (v1.opcode != 0);
                    let unit_cycles: u64 = if mxu_active {
                        8
                    } else if vec_active {
                        2
                    } else {
                        1
                    };
                    cur_cycle = cur_cycle.saturating_add(unit_cycles + stall);

                    let pc_key = u32::try_from(b_idx * 64).unwrap_or(0);
                    vm.pc = pc_key;
                    vm.step_vliw_bundle(bundle);
                    if m0.opcode != 0 {
                        last_written_dst_vreg = (m0.acc_vreg & 255) as u8;
                    } else if v0.opcode != 0 {
                        last_written_dst_vreg = (v0.dst_vreg & 255) as u8;
                    } else if x0.opcode != 0 {
                        last_written_dst_vreg = (x0.dst_vreg & 255) as u8;
                    }

                    if bundle.dma_slot.sync_flag_id != 0 {
                        max_sync_flag = max_sync_flag.max(u64::from(bundle.dma_slot.sync_flag_id));
                    }

                    // Collective RDMA over 3D torus ICI fabric when `collective_op >= 14`
                    if let Some(ici) = fabric
                        && bundle.dma_slot.collective_op >= 14
                    {
                        let empty_tile: &[u8] = &[];
                        let cur_tile = vm
                            .vreg_tiles
                            .get(&last_written_dst_vreg)
                            .map_or(empty_tile, Vec::as_slice);
                        let et = ElementType::from_raw(i32::from(v0.element_type))
                            .unwrap_or(ElementType::F32);
                        let reduced = ici.post_and_reduce_collective(
                            bundle.dma_slot.sync_flag_id.max(1),
                            device_id,
                            bundle.dma_slot.collective_op,
                            et,
                            cur_tile,
                        );
                        vm.vreg_tiles.insert(last_written_dst_vreg, reduced);
                    }

                    if record_trace_ring {
                        let mxu_dim: u64 =
                            if matches!(generation, TpuGeneration::V6e | TpuGeneration::V7x) {
                                256
                            } else {
                                128
                            };
                        let flops = if mxu_active {
                            2 * mxu_dim * mxu_dim * 8
                        } else if vec_active {
                            8 * 128
                        } else {
                            0
                        };
                        let rec = HardwareTraceRingRecord {
                            start_cycle: step_start,
                            duration_cycles: u32::try_from(cur_cycle - step_start).unwrap_or(1),
                            pc_offset: u32::try_from(b_idx * bundle_width).unwrap_or(0),
                            flops_retired: flops,
                            hbm_bytes_transferred: if bundle.dma_slot.dma_opcode != 0 {
                                4096
                            } else {
                                0
                            },
                            unit_tag: 1,
                        };
                        let ring_off =
                            HBM_XPLANE_TRACE_RING_BASE + u64::from(*trace_cursor & 1023) * 32;
                        pending_trace_writes.push((ring_off, rec.to_le_bytes()));
                        *trace_cursor = trace_cursor.wrapping_add(1);
                        trace_emitted += 1;
                    }
                }
            }
        }

        // 4. Fetch & decode optional SparseCore V2 (16 B) or V3 (24 B) binary stream from `HBM[0x00C0_0000]`
        let mut sc_retired = 0_u32;
        if sc_imem_byte_len > 0 {
            if used_resident_slot_fast_hit
                && matches!(exec_backend, ExecBackend::Rodata(_))
                && !record_trace_ring
            {
                let sc_bw = if matches!(generation, TpuGeneration::V6e | TpuGeneration::V7x)
                    && (sc_imem_byte_len % SparseCoreV3Codec::BUNDLE_BYTES) == 0
                {
                    SparseCoreV3Codec::BUNDLE_BYTES
                } else {
                    SparseCoreV2Codec::BUNDLE_BYTES
                };
                sc_retired = u32::try_from(sc_imem_byte_len / sc_bw).unwrap_or(0);
                cur_cycle = cur_cycle.saturating_add(u64::from(sc_retired) * 4);
            } else {
                let raw_sc = hbm
                    .lock()
                    .read_bytes(HBM_IMEM_SPARSECORE_BASE, sc_imem_byte_len);
                let is_v3 = matches!(generation, TpuGeneration::V6e | TpuGeneration::V7x)
                    && (sc_imem_byte_len % SparseCoreV3Codec::BUNDLE_BYTES) == 0
                    && raw_sc.first().copied() == Some(SparseCoreV3Codec::MAGIC);
                if is_v3 {
                    for (idx, chunk) in raw_sc
                        .chunks_exact(SparseCoreV3Codec::BUNDLE_BYTES)
                        .enumerate()
                    {
                        let inst =
                            SparseCoreV3Codec::decode(chunk, u32::try_from(idx * 24).unwrap_or(0))?;
                        let step_start = cur_cycle;
                        cur_cycle = cur_cycle.saturating_add(4);
                        max_sync_flag = max_sync_flag.max(u64::from(inst.sync_flag_id));
                        if let ExecBackend::ArchitecturalVm(ref mut vm) = exec_backend
                            && inst.op == SparseCoreOp::SpmemGatherDma
                            && let (Some(&(tbl_addr, tbl_len)), Some(&(idx_addr, idx_len))) =
                                (inputs.first(), inputs.get(1))
                        {
                            let (tbl_bytes, idx_bytes) = {
                                let g = hbm.lock();
                                (
                                    g.read_bytes(tbl_addr, tbl_len),
                                    g.read_bytes(idx_addr, idx_len),
                                )
                            };
                            let row_et = if inst.quant_mode == 1 {
                                ElementType::Bf16
                            } else {
                                ElementType::F32
                            };
                            let gathered = EmbeddingGatherDedupEngine::forward_gather_raw_rows(
                                &tbl_bytes, &idx_bytes, row_et, 0,
                            );
                            if !gathered.is_empty() {
                                vm.vreg_tiles.insert(last_written_dst_vreg, gathered);
                            }
                        }
                        if record_trace_ring {
                            let rec = HardwareTraceRingRecord {
                                start_cycle: step_start,
                                duration_cycles: 4,
                                pc_offset: u32::try_from(idx * 24).unwrap_or(0),
                                flops_retired: u64::from(inst.vector_lanes) * 4,
                                hbm_bytes_transferred: 256,
                                unit_tag: 2,
                            };
                            let ring_off =
                                HBM_XPLANE_TRACE_RING_BASE + u64::from(*trace_cursor & 1023) * 32;
                            pending_trace_writes.push((ring_off, rec.to_le_bytes()));
                            *trace_cursor = trace_cursor.wrapping_add(1);
                            trace_emitted += 1;
                        }
                        sc_retired += 1;
                    }
                } else if (sc_imem_byte_len % SparseCoreV2Codec::BUNDLE_BYTES) == 0 {
                    for (idx, chunk) in raw_sc
                        .chunks_exact(SparseCoreV2Codec::BUNDLE_BYTES)
                        .enumerate()
                    {
                        let inst =
                            SparseCoreV2Codec::decode(chunk, u32::try_from(idx * 16).unwrap_or(0))?;
                        let step_start = cur_cycle;
                        cur_cycle = cur_cycle.saturating_add(4);
                        max_sync_flag = max_sync_flag.max(u64::from(inst.sync_flag_id));
                        if let ExecBackend::ArchitecturalVm(ref mut vm) = exec_backend
                            && inst.op == SparseCoreOp::SpmemGatherDma
                            && let (Some(&(tbl_addr, tbl_len)), Some(&(idx_addr, idx_len))) =
                                (inputs.first(), inputs.get(1))
                        {
                            let (tbl_bytes, idx_bytes) = {
                                let g = hbm.lock();
                                (
                                    g.read_bytes(tbl_addr, tbl_len),
                                    g.read_bytes(idx_addr, idx_len),
                                )
                            };
                            let gathered = EmbeddingGatherDedupEngine::forward_gather_raw_rows(
                                &tbl_bytes,
                                &idx_bytes,
                                ElementType::F32,
                                0,
                            );
                            if !gathered.is_empty() {
                                vm.vreg_tiles.insert(last_written_dst_vreg, gathered);
                            }
                        }
                        if record_trace_ring {
                            let rec = HardwareTraceRingRecord {
                                start_cycle: step_start,
                                duration_cycles: 4,
                                pc_offset: u32::try_from(idx * 16).unwrap_or(0),
                                flops_retired: 256,
                                hbm_bytes_transferred: 128,
                                unit_tag: 2,
                            };
                            let ring_off =
                                HBM_XPLANE_TRACE_RING_BASE + u64::from(*trace_cursor & 1023) * 32;
                            pending_trace_writes.push((ring_off, rec.to_le_bytes()));
                            *trace_cursor = trace_cursor.wrapping_add(1);
                            trace_emitted += 1;
                        }
                        sc_retired += 1;
                    }
                } else {
                    return Err(LibTpuError::SparseCoreCodecError {
                        core_id: 0,
                        pc_offset: 0,
                        reason: format!("SparseCore IMEM length {sc_imem_byte_len} misaligned"),
                    });
                }
            }
        }
        if !pending_trace_writes.is_empty() {
            let mut hbm_guard = hbm.lock();
            for (ring_off, rec_bytes) in pending_trace_writes {
                hbm_guard.write_bytes(ring_off, &rec_bytes);
            }
        }

        // 5. Commit output VREG tiles or structured `CompiledProgram` results back to output HBM buffers
        let mut inline_cached_outs: Option<CachedProgramOutputs> = None;
        match exec_backend {
            ExecBackend::Rodata(rodata_prog) => {
                let (structured_outs, in_place_mask) =
                    precomputed_zero_copy_outs.unwrap_or_else(|| {
                        let outs = THREAD_RODATA_CORE_VM.with(|cell| {
                            cell.borrow_mut().execute_compiled_program_typed_slots(
                                rodata_prog,
                                typed_rodata_inputs,
                                outputs.len(),
                            )
                        });
                        (outs, Vec::new())
                    });
                let all_in_place =
                    in_place_mask.len() == outputs.len() && in_place_mask.iter().all(|&m| m);
                if !all_in_place {
                    let mut captured: CachedProgramOutputs =
                        smallvec::SmallVec::with_capacity(if max_cached_bytes > 0 {
                            outputs.len()
                        } else {
                            0
                        });
                    let mut any_captured = false;
                    ExecutionScratchPool::with_thread_local(|pool| {
                        let mut hbm_guard = hbm.lock();
                        for (out_idx, (&(out_addr, out_len), mut out_bytes)) in
                            outputs.iter().zip(structured_outs).enumerate()
                        {
                            if in_place_mask.get(out_idx).copied().unwrap_or(false) {
                                if max_cached_bytes > 0 {
                                    captured.push(None);
                                }
                                continue;
                            }
                            if out_addr != 0 && out_len > 0 {
                                if out_bytes.len() != out_len {
                                    out_bytes.resize(out_len, 0);
                                }
                                let cache_this =
                                    max_cached_bytes > 0 && out_len <= max_cached_bytes;
                                if out_len >= HBM_SLAB_MIN_BYTES {
                                    if cache_this {
                                        captured.push(Some(out_bytes.clone()));
                                        any_captured = true;
                                    } else if max_cached_bytes > 0 {
                                        captured.push(None);
                                    }
                                    hbm_guard.write_owned_bytes(out_addr, out_bytes);
                                } else {
                                    hbm_guard.write_bytes(out_addr, &out_bytes);
                                    if cache_this {
                                        captured.push(Some(out_bytes));
                                        any_captured = true;
                                    } else {
                                        if max_cached_bytes > 0 {
                                            captured.push(None);
                                        }
                                        pool.recycle_bytes(out_bytes);
                                    }
                                }
                            } else {
                                if max_cached_bytes > 0 {
                                    captured.push(None);
                                }
                                pool.recycle_bytes(out_bytes);
                            }
                        }
                        drop(hbm_guard);
                    });
                    if any_captured {
                        inline_cached_outs = Some(captured);
                    }
                }
            }
            ExecBackend::ArchitecturalVm(ref vm) => {
                let mut hbm_guard = hbm.lock();
                for (out_idx, &(out_addr, out_len)) in outputs.iter().enumerate() {
                    if out_addr == 0 || out_len == 0 {
                        continue;
                    }
                    let candidate_slot = decoded_entry
                        .cmem_output_slots
                        .get(out_idx)
                        .copied()
                        .unwrap_or(((inputs.len() + out_idx) & 255) as u8);
                    let empty_out: &[u8] = &[];
                    let tile_bytes = vm
                        .vreg_tiles
                        .get(&candidate_slot)
                        .or_else(|| vm.vreg_tiles.get(&last_written_dst_vreg))
                        .map_or(empty_out, Vec::as_slice);
                    if tile_bytes.len() == out_len {
                        hbm_guard.write_bytes(out_addr, tile_bytes);
                    } else {
                        let mut padded = vec![0_u8; out_len];
                        for (d, &s) in padded.iter_mut().zip(tile_bytes.iter()) {
                            *d = s;
                        }
                        hbm_guard.write_bytes(out_addr, &padded);
                    }
                }
            }
        }

        Ok((
            BitstreamExecutionSummary {
                cycles_elapsed: cur_cycle - base_cycle,
                tc_bundles_retired: u32::try_from(bundles.len()).unwrap_or(0),
                sc_instructions_retired: sc_retired,
                final_pc_bytes: imem_byte_len as u64,
                final_sync_flag: max_sync_flag,
                trace_records_emitted: trace_emitted,
            },
            inline_cached_outs,
        ))
    }
}

/// Coverage tests for resident `IMEM` TLS slot misses and in-place donated Adagrad HBM dispatch.
#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod bitstream_executor_cov_tests {
    #[allow(clippy::wildcard_imports)]
    use super::*;

    /// Compiles a 4-input, 2-output `F32` `SparseCore` Adagrad MLIR program for HBM execution tests.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if MLIR compilation fails.
    fn compile_donated_adagrad_prog() -> LibTpuResult<CompiledProgram> {
        let mlir = "module @exec_donated_adagrad {\n\
          func.func @main(%t: tensor<4096x16xf32>, %a: tensor<4096x16xf32>, %ix: tensor<4xi32>, %gr: tensor<4x16xf32>) -> (tensor<4096x16xf32>, tensor<4096x16xf32>) {\n\
            %ix2 = stablehlo.broadcast_in_dim %ix, dims = [0] : (tensor<4xi32>) -> tensor<4x1xi32>\n\
            %gsq = stablehlo.multiply %gr, %gr : tensor<4x16xf32>\n\
            %a_next = \"stablehlo.scatter\"(%a, %ix2, %gsq) <{\n\
              scatter_dimension_numbers = #stablehlo.scatter<\n\
                update_window_dims = [1],\n\
                inserted_window_dims = [0],\n\
                scatter_dims_to_operand_dims = [0],\n\
                index_vector_dim = 1>\n\
            }> ({\n\
              ^bb0(%l0: tensor<f32>, %r0: tensor<f32>):\n\
                %s0 = stablehlo.add %l0, %r0 : tensor<f32>\n\
                stablehlo.return %s0 : tensor<f32>\n\
            }) : (tensor<4096x16xf32>, tensor<4x1xi32>, tensor<4x16xf32>) -> tensor<4096x16xf32>\n\
            %ag = \"stablehlo.gather\"(%a_next, %ix2) <{\n\
              dimension_numbers = #stablehlo.gather<\n\
                offset_dims = [1],\n\
                collapsed_slice_dims = [0],\n\
                start_index_map = [0],\n\
                index_vector_dim = 1>,\n\
              slice_sizes = array<i64: 1, 16>\n\
            }> : (tensor<4096x16xf32>, tensor<4x1xi32>) -> tensor<4x16xf32>\n\
            %sq = stablehlo.sqrt %ag : tensor<4x16xf32>\n\
            %eps_s = stablehlo.constant dense<1.0e-6> : tensor<f32>\n\
            %eps = stablehlo.broadcast_in_dim %eps_s, dims = [] : (tensor<f32>) -> tensor<4x16xf32>\n\
            %den = stablehlo.add %sq, %eps : tensor<4x16xf32>\n\
            %lr_s = stablehlo.constant dense<-0.05> : tensor<f32>\n\
            %lr = stablehlo.broadcast_in_dim %lr_s, dims = [] : (tensor<f32>) -> tensor<4x16xf32>\n\
            %num = stablehlo.multiply %lr, %gr : tensor<4x16xf32>\n\
            %upd = stablehlo.divide %num, %den : tensor<4x16xf32>\n\
            %t_next = \"stablehlo.scatter\"(%t, %ix2, %upd) <{\n\
              scatter_dimension_numbers = #stablehlo.scatter<\n\
                update_window_dims = [1],\n\
                inserted_window_dims = [0],\n\
                scatter_dims_to_operand_dims = [0],\n\
                index_vector_dim = 1>\n\
            }> ({\n\
              ^bb0(%l1: tensor<f32>, %r1: tensor<f32>):\n\
                %s1 = stablehlo.add %l1, %r1 : tensor<f32>\n\
                stablehlo.return %s1 : tensor<f32>\n\
            }) : (tensor<4096x16xf32>, tensor<4x1xi32>, tensor<4x16xf32>) -> tensor<4096x16xf32>\n\
            return %t_next, %a_next : tensor<4096x16xf32>, tensor<4096x16xf32>\n\
          }\n\
        }\n";
        CompiledProgram::compile("mlir", mlir.as_bytes(), &[])
    }

    /// Exercises unregistered resident slot lookup and empty-bundle TLS slot guard.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if compilation or bitstream execution fails.
    #[test]
    fn test_resident_slot_unregistered_and_empty_bundle_guard() -> LibTpuResult<()> {
        let hbm = Arc::new(Mutex::new(SparseHbmStore::new()));
        let simple = CompiledProgram::compile(
            "mlir",
            b"module { func.func @main(%x: tensor<4xf32>) -> tensor<4xf32> { return %x : tensor<4xf32> } }",
            &[],
        )?;
        let simple_imem = simple.relocate_generation_bitstream(TpuGeneration::V5e, &[], &[]);
        hbm.lock().write_bytes(0x0200_0000, &[0_u8; 16]);

        let unreg_iova = HBM_IMEM_TENSORCORE_BASE + 0x0002_0000;
        hbm.lock().write_bytes(unreg_iova, &simple_imem);
        let mut tc = 0_u32;
        let _ = ArchitecturalBitStreamEngine::execute_from_hbm(
            TpuGeneration::V5e,
            DeviceId(0),
            &hbm,
            None,
            unreg_iova,
            simple_imem.len(),
            0,
            0,
            &[(0x0200_0000, 16)],
            &[(0x0200_1000, 16)],
            0,
            &mut tc,
        )?;

        let empty_slot_iova = HBM_IMEM_TENSORCORE_BASE + 0x0002_1000;
        hbm.lock().write_bytes(empty_slot_iova, &simple_imem);
        register_resident_imem_slot_entry(empty_slot_iova, TpuGeneration::V5e, &[], &simple);
        for _ in 0..2 {
            let _ = ArchitecturalBitStreamEngine::execute_from_hbm(
                TpuGeneration::V5e,
                DeviceId(0),
                &hbm,
                None,
                empty_slot_iova,
                simple_imem.len(),
                0,
                0,
                &[(0x0200_0000, 16)],
                &[(0x0200_1000, 16)],
                0,
                &mut tc,
            )?;
        }
        global_resident_imem_slot_cache()
            .lock()
            .remove(&(TpuGeneration::V5e as u8, empty_slot_iova));
        bump_resident_slot_cache_epoch();
        Ok(())
    }

    /// Exercises donated 2-table Adagrad in-place execution and bounds errors via `execute_from_hbm`.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if compilation or valid bitstream execution fails.
    #[test]
    fn test_donated_adagrad_borrowed_slices_and_hbm_exec() -> LibTpuResult<()> {
        let hbm = Arc::new(Mutex::new(SparseHbmStore::new()));
        let adagrad_prog = compile_donated_adagrad_prog()?;
        let tbl_bytes = 4_096 * 16 * 4;
        let t_addr = 0x1000_0000_u64;
        let a_addr = 0x2000_0000_u64;
        let ix_addr = 0x3000_0000_u64;
        let gr_addr = 0x4000_0000_u64;
        {
            let mut g = hbm.lock();
            g.write_owned_bytes(t_addr, vec![0_u8; tbl_bytes]);
            g.write_owned_bytes(a_addr, vec![0_u8; tbl_bytes]);
            g.write_owned_bytes(
                ix_addr,
                bytemuck::cast_slice::<i32, u8>(&[0_i32, 1, 2, 3]).to_vec(),
            );
            g.write_owned_bytes(gr_addr, vec![0_u8; HBM_SLAB_MIN_BYTES]);
        }
        let inputs = [
            (t_addr, tbl_bytes),
            (a_addr, tbl_bytes),
            (ix_addr, 16),
            (gr_addr, 4 * 16 * 4),
        ];
        let outputs = [(t_addr, tbl_bytes), (a_addr, tbl_bytes)];
        let borrowed_res = ArchitecturalBitStreamEngine::try_execute_rodata_borrowed_slices(
            &hbm,
            &adagrad_prog,
            &inputs,
            &outputs,
        )?;
        assert!(borrowed_res.is_some());

        let cmem = adagrad_prog.serialize();
        let imem = adagrad_prog.relocate_generation_bitstream(TpuGeneration::V5e, &[], &[]);
        {
            let mut g = hbm.lock();
            g.write_bytes(HBM_IMEM_TENSORCORE_BASE, &imem);
            g.write_bytes(HBM_CMEM_RODATA_BASE, &cmem);
        }
        ArchitecturalBitStreamEngine::clear_program_cache();
        let mut tc = 0_u32;
        let summary = {
            let _prof_guard = PROFILER_TEST_SERIAL_LOCK.lock();
            ArchitecturalBitStreamEngine::execute_from_hbm(
                TpuGeneration::V5e,
                DeviceId(0),
                &hbm,
                None,
                HBM_IMEM_TENSORCORE_BASE,
                imem.len(),
                cmem.len(),
                0,
                &inputs,
                &outputs,
                0,
                &mut tc,
            )?
        };
        assert_eq!(summary.trace_records_emitted, 0);
        assert!(summary.tc_bundles_retired >= 1);

        hbm.lock().write_bytes(
            ix_addr,
            bytemuck::cast_slice::<i32, u8>(&[0_i32, 99_999, 2, 3]),
        );
        assert!(matches!(
            ArchitecturalBitStreamEngine::try_execute_rodata_borrowed_slices(
                &hbm,
                &adagrad_prog,
                &inputs,
                &outputs,
            ),
            Err(LibTpuError::EmbeddingScatterBoundsError(_))
        ));
        let oob_exec = {
            let _prof_guard = PROFILER_TEST_SERIAL_LOCK.lock();
            ArchitecturalBitStreamEngine::execute_from_hbm(
                TpuGeneration::V5e,
                DeviceId(0),
                &hbm,
                None,
                HBM_IMEM_TENSORCORE_BASE,
                imem.len(),
                cmem.len(),
                0,
                &inputs,
                &outputs,
                0,
                &mut tc,
            )
        };
        assert!(matches!(
            oob_exec,
            Err(LibTpuError::EmbeddingScatterBoundsError(_))
        ));
        Ok(())
    }

    /// Covers `0`-byte unpadded parameter shapes (`unpadded == 0 -> raw_len`) in both
    /// [`ArchitecturalBitStreamEngine::try_execute_rodata_borrowed_slices`] and
    /// [`ArchitecturalBitStreamEngine::execute_from_hbm`].
    #[test]
    fn test_zero_byte_parameter_shape_rodata_and_hbm_exec() -> LibTpuResult<()> {
        let hbm = Arc::new(Mutex::new(SparseHbmStore::new()));
        let zero_param_prog = CompiledProgram::compile(
            "mlir",
            br"module @zero_p { func.func @main(%x: tensor<0xf32>) -> tensor<0xf32> { %t = stablehlo.negate %x : tensor<0xf32> %y = stablehlo.abs %t : tensor<0xf32> return %y : tensor<0xf32> } }",
            b"",
        )?;
        let in_addr = 0x5000_0000_u64;
        let out_addr = 0x6000_0000_u64;
        {
            let mut g = hbm.lock();
            g.write_owned_bytes(in_addr, vec![0_u8; HBM_SLAB_MIN_BYTES]);
            g.write_owned_bytes(out_addr, vec![0_u8; HBM_SLAB_MIN_BYTES]);
        }
        let borrowed = ArchitecturalBitStreamEngine::try_execute_rodata_borrowed_slices(
            &hbm,
            &zero_param_prog,
            &[(in_addr, 16)],
            &[(out_addr, 16)],
        )?;
        assert!(borrowed.is_some());

        let cmem = zero_param_prog.serialize();
        let imem = zero_param_prog.relocate_generation_bitstream(TpuGeneration::V5e, &[], &[]);
        {
            let mut g = hbm.lock();
            g.write_bytes(HBM_IMEM_TENSORCORE_BASE, &imem);
            g.write_bytes(HBM_CMEM_RODATA_BASE, &cmem);
        }
        ArchitecturalBitStreamEngine::clear_program_cache();
        let mut tc = 0_u32;
        // `< 64 KiB` input slice makes `prefers_borrowed_slice_execution` return `false`,
        // exercising the typed scratch-pool fallback at line 1061 with `unpadded == 0`.
        let summary = {
            let _prof_guard = PROFILER_TEST_SERIAL_LOCK.lock();
            ArchitecturalBitStreamEngine::execute_from_hbm(
                TpuGeneration::V5e,
                DeviceId(0),
                &hbm,
                None,
                HBM_IMEM_TENSORCORE_BASE,
                imem.len(),
                cmem.len(),
                0,
                &[(in_addr, 16)],
                &[(out_addr, 16)],
                0,
                &mut tc,
            )?
        };
        assert!(summary.tc_bundles_retired >= 1);
        Ok(())
    }
}
