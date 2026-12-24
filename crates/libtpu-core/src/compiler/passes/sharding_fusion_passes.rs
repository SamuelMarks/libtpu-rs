//! Phased compilation pipeline, shape inference, GSPMD/Shardy propagation, and HLO fusion.

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;
use crate::proto::ProtoSchemaMessage as _;

impl CompiledProgram {
    /// Executes a named compilation phase (`PJRT_PhaseCompile_RunPhase`).
    ///
    /// # Arguments
    ///
    /// * `phase_name` - Name of the compilation phase from [`COMPILATION_PHASE_NAMES`].
    /// * `input_bytes` - Input program or intermediate phase bytes.
    /// * `compile_options` - Serialized `CompileOptionsProto` bytes.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::PhaseCompilationFailed`] if `phase_name` is unknown or compilation fails.
    pub fn run_compilation_phase(
        phase_name: &str,
        input_bytes: &[u8],
        compile_options: &[u8],
    ) -> LibTpuResult<Vec<u8>> {
        let Some(phase_idx) = COMPILATION_PHASE_NAMES
            .iter()
            .position(|&p| p == phase_name)
        else {
            return Err(LibTpuError::PhaseCompilationFailed {
                phase_name: String::from(phase_name),
                reason: format!("Unknown compilation phase '{phase_name}'"),
            });
        };
        let raw_program = if let Ok(partial) = PjRtPartialProgramProto::decode_proto(input_bytes) {
            let allowed_consumer = partial.consumer_phases.is_empty()
                || (partial.producer_phase == phase_name)
                    | partial.consumer_phases.iter().any(|c| c == phase_name);
            if !allowed_consumer {
                return Err(LibTpuError::PhaseCompilationFailed {
                    phase_name: String::from(phase_name),
                    reason: format!(
                        "Partial program produced by '{}' does not list '{phase_name}' in consumer_phases {:?}",
                        partial.producer_phase, partial.consumer_phases
                    ),
                });
            }
            if partial.program.is_empty() {
                input_bytes.to_vec()
            } else {
                partial.program
            }
        } else {
            input_bytes.to_vec()
        };
        let mut prog = if let Ok(existing) = Self::deserialize(&raw_program) {
            existing
        } else {
            Self::compile("mlir", &raw_program, compile_options).map_err(|e| {
                LibTpuError::PhaseCompilationFailed {
                    phase_name: String::from(phase_name),
                    reason: e.to_string(),
                }
            })?
        };
        match phase_idx {
            0 => {
                prog.pass_hlo_verification_and_shape_inference();
                prog.pass_spmd_sharding_propagation();
                prog.pass_spmd_partitioning();
            }
            1 => {
                prog.pass_tpu_layout_assignment_and_tiling();
                prog.pass_dot_decomposer();
            }
            2 => {
                let _ = prog.pass_prng_bitwise_fusion();
                prog.pass_algebraic_simplifier();
                prog.pass_constant_folding();
                prog.pass_common_subexpression_elimination();
                prog.pass_vmem_scratchpad_allocation();
            }
            3 => {
                prog.pass_tpu_custom_call_lowering();
                prog.pass_hlo_operator_fusion();
                prog.pass_llo_vliw_bundle_scheduling();
                prog.pass_vliw_bundle_packing();
                let tpu_gen = crate::config::global_init_config().generation;
                let mut llo_ir = LloInstructionSelector::new(tpu_gen)
                    .select_from_bundles(&prog.name, &prog.instruction_bundles);
                let _ = LloRegisterAllocator::new(tpu_gen).allocate(&mut llo_ir);
                let _ = LloVliwBundlePacker::new(tpu_gen).pack_ir(&llo_ir);
            }
            _ => {
                prog.run_all_passes();
            }
        }
        prog.memory_stats.temp_size_in_bytes = 256 * (i64::try_from(phase_idx).unwrap_or(0) + 1);
        Ok(prog.serialize())
    }

    /// Executes a named compilation phase and wraps the resulting artifact in a wire-compatible
    /// [`PjRtPartialProgramProto`] (`xla/pjrt/proto/pjrt_partial_program.proto`).
    ///
    /// # Arguments
    ///
    /// * `phase_name` - Name of the compilation phase from [`COMPILATION_PHASE_NAMES`].
    /// * `input_bytes` - Raw program bytes or serialized [`PjRtPartialProgramProto`].
    /// * `compile_options` - Serialized `CompileOptionsProto` bytes.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::PhaseCompilationFailed`] if `phase_name` is unknown or compilation fails.
    pub fn run_compilation_phase_proto(
        phase_name: &str,
        input_bytes: &[u8],
        compile_options: &[u8],
    ) -> LibTpuResult<PjRtPartialProgramProto> {
        let artifact = Self::run_compilation_phase(phase_name, input_bytes, compile_options)?;
        let phase_idx = COMPILATION_PHASE_NAMES
            .iter()
            .position(|&p| p == phase_name)
            .unwrap_or(0);
        let consumer_phases: Vec<String> = COMPILATION_PHASE_NAMES
            .get(phase_idx + 1..)
            .unwrap_or(&[])
            .iter()
            .map(|&s| String::from(s))
            .collect();
        Ok(PjRtPartialProgramProto {
            program: artifact,
            program_format: String::from("ltpuexec"),
            producer_phase: String::from(phase_name),
            consumer_phases,
            version: String::from(crate::LIBTPU_PYPI_VERSION),
            program_name: String::from("tpu_partial_program"),
        })
    }

    /// Executes a named `PJRT_PhaseCompile_Extension` phase and emits a wire-exact [`PjRtPartialProgramProto`] whose final `"binary_serialization"` stage carries a
    ///
    /// Riegeli-framed `xla.TpuExecutableProto` (`program_format = "tpu_executable_proto"`, §10.1).
    ///
    /// # Arguments
    ///
    /// * `phase_name` - Name of the compilation phase from [`COMPILATION_PHASE_NAMES`].
    /// * `input_bytes` - Raw program bytes or serialized [`PjRtPartialProgramProto`].
    /// * `compile_options` - Serialized `CompileOptionsProto` bytes.
    /// * `generation` - Target [`crate::types::TpuGeneration`].
    /// * `compression` - Segment compression mode ([`crate::proto::TpuCompressionTypeProto`]).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if `phase_name` is unknown, compilation fails, or `IMEM` encoding fails.
    pub fn run_compilation_phase_wire_exact_proto(
        phase_name: &str,
        input_bytes: &[u8],
        compile_options: &[u8],
        generation: crate::types::TpuGeneration,
        compression: crate::proto::TpuCompressionTypeProto,
    ) -> LibTpuResult<PjRtPartialProgramProto> {
        let mut partial =
            Self::run_compilation_phase_proto(phase_name, input_bytes, compile_options)?;
        if phase_name == "binary_serialization" {
            let prog = Self::deserialize(&partial.program)?;
            let (exec_pb, _) = prog.to_wire_exact_tpu_executable_proto(generation, compression)?;
            partial.program =
                crate::hal::physical_dispatcher::serialize_wire_exact_riegeli_executable(
                    &exec_pb,
                    crate::proto::RiegeliChunkCompression::Brotli,
                );
            partial.program_format = String::from("tpu_executable_proto");
            partial.program_name = prog.name;
        }
        Ok(partial)
    }

    /// Inspects a serialized [`PjRtPartialProgramProto`] artifact, returning its decoded metadata
    /// and embedded [`CompiledProgram`].
    ///
    /// # Arguments
    ///
    /// * `partial_bytes` - Wire-encoded [`PjRtPartialProgramProto`] bytes.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::PhaseCompilationFailed`] if decoding fails or `program` is empty.
    pub fn inspect_partial_program(
        partial_bytes: &[u8],
    ) -> LibTpuResult<(PjRtPartialProgramProto, Self)> {
        let partial = PjRtPartialProgramProto::decode_proto(partial_bytes).map_err(|e| {
            LibTpuError::PhaseCompilationFailed {
                phase_name: String::from("inspect"),
                reason: e.to_string(),
            }
        })?;
        if partial.program.is_empty() {
            return Err(LibTpuError::PhaseCompilationFailed {
                phase_name: partial.producer_phase,
                reason: String::from("Partial program payload is empty"),
            });
        }
        let prog = Self::deserialize(&partial.program).map_err(|e| {
            LibTpuError::PhaseCompilationFailed {
                phase_name: partial.producer_phase.clone(),
                reason: e.to_string(),
            }
        })?;
        Ok((partial, prog))
    }

    /// Executes all 5 `PJRT_PhaseCompile` phases sequentially (`0 -> 1 -> 2 -> 3 -> 4`), feeding each
    /// phase's serialized [`PjRtPartialProgramProto`] into the next phase.
    ///
    /// # Arguments
    ///
    /// * `input_bytes` - Initial MLIR/HLO source bytes.
    /// * `compile_options` - Serialized `CompileOptionsProto` bytes.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::PhaseCompilationFailed`] if any phase fails.
    pub fn run_five_phase_pipeline(
        input_bytes: &[u8],
        compile_options: &[u8],
    ) -> LibTpuResult<Vec<PjRtPartialProgramProto>> {
        let mut stages = Vec::with_capacity(COMPILATION_PHASE_NAMES.len());
        let mut current_bytes = input_bytes.to_vec();
        for phase_name in COMPILATION_PHASE_NAMES.iter().copied() {
            let partial =
                Self::run_compilation_phase_proto(phase_name, &current_bytes, compile_options)?;
            current_bytes = partial.encode_proto();
            stages.push(partial);
        }
        Ok(stages)
    }

    /// Computes the output [`Shape`] produced by reducing `first_op_shape` across `reduce_dims`.
    ///
    /// # Arguments
    ///
    /// * `first_op_shape` - Input operand [`Shape`].
    /// * `reduce_dims` - Sorted or unsorted list of reduced axis indices.
    pub(super) fn reduced_axis_shape(first_op_shape: &Shape, reduce_dims: &[usize]) -> Shape {
        let mut dims: Vec<i64> = first_op_shape
            .dims
            .iter()
            .enumerate()
            .filter(|(ax, _)| !reduce_dims.contains(ax))
            .map(|(_, &d)| d)
            .collect();
        if dims.is_empty() {
            dims.push(1);
        }
        let rank = dims.len();
        Shape {
            element_type: first_op_shape.element_type,
            dims,
            dynamic_dims: vec![false; rank],
            layout: MemoryLayout::default_tpu_tiled(rank),
        }
    }

    /// Infers the output [`Shape`] for a single [`TpuInstructionBundle`] from its attributes
    /// and the current SSA `slot_shapes` table.
    ///
    /// # Arguments
    ///
    /// * `bundle` - Instruction bundle to infer the output shape for.
    /// * `slot_shapes` - Mapping from SSA register slot index to known [`Shape`].
    /// * `fallback_shape` - Default fallback [`Shape`] when no operand shape is known.
    #[allow(clippy::too_many_lines)]
    pub(super) fn infer_bundle_output_shape(
        bundle: &TpuInstructionBundle,
        slot_shapes: &std::collections::BTreeMap<usize, Shape>,
        fallback_shape: &Shape,
    ) -> Shape {
        if let Some(existing) = &bundle.attrs.output_shape {
            return existing.clone();
        }
        let first_op_shape = bundle
            .operand_slots
            .first()
            .and_then(|s| slot_shapes.get(s))
            .unwrap_or(fallback_shape);
        match bundle.opcode {
            TpuOpCode::Constant if bundle.attrs.has_constant_payload() => {
                let elem_bytes = first_op_shape.element_type.byte_size().max(1);
                let count = i64::try_from(bundle.attrs.constant_payload().len() / elem_bytes)
                    .unwrap_or(1)
                    .max(1);
                Shape {
                    element_type: first_op_shape.element_type,
                    dims: vec![count],
                    dynamic_dims: vec![false],
                    layout: MemoryLayout::default_tpu_tiled(1),
                }
            }
            TpuOpCode::Transpose => {
                let dims: Vec<i64> = bundle
                    .attrs
                    .permutation
                    .iter()
                    .map(|&axis| first_op_shape.dims.get(axis).copied().unwrap_or(1))
                    .collect();
                let rank = dims.len();
                Shape {
                    element_type: first_op_shape.element_type,
                    dims,
                    dynamic_dims: vec![false; rank],
                    layout: MemoryLayout::default_tpu_tiled(rank),
                }
            }
            TpuOpCode::Slice => {
                let dims: Vec<i64> = bundle
                    .attrs
                    .slice_limits
                    .iter()
                    .enumerate()
                    .map(|(ax, &lim)| {
                        let start = bundle.attrs.slice_starts.get(ax).copied().unwrap_or(0);
                        let stride = bundle
                            .attrs
                            .slice_strides
                            .get(ax)
                            .copied()
                            .unwrap_or(1)
                            .max(1);
                        let extent = lim.saturating_sub(start).div_ceil(stride).max(1);
                        i64::try_from(extent).unwrap_or(1)
                    })
                    .collect();
                let rank = dims.len();
                Shape {
                    element_type: first_op_shape.element_type,
                    dims,
                    dynamic_dims: vec![false; rank],
                    layout: MemoryLayout::default_tpu_tiled(rank),
                }
            }
            TpuOpCode::Pad => {
                let mut dims = Vec::with_capacity(first_op_shape.dims.len());
                for (ax, &base_d) in first_op_shape.dims.iter().enumerate() {
                    let low =
                        i64::try_from(bundle.attrs.pad_edge_low.get(ax).copied().unwrap_or(0))
                            .unwrap_or(0);
                    let high =
                        i64::try_from(bundle.attrs.pad_edge_high.get(ax).copied().unwrap_or(0))
                            .unwrap_or(0);
                    let inter =
                        i64::try_from(bundle.attrs.pad_interior.get(ax).copied().unwrap_or(0))
                            .unwrap_or(0);
                    let gaps = (base_d - 1).max(0).saturating_mul(inter);
                    dims.push(
                        base_d
                            .saturating_add(low)
                            .saturating_add(high)
                            .saturating_add(gaps),
                    );
                }
                let rank = dims.len();
                Shape {
                    element_type: first_op_shape.element_type,
                    dims,
                    dynamic_dims: vec![false; rank],
                    layout: MemoryLayout::default_tpu_tiled(rank),
                }
            }
            TpuOpCode::Concatenate => {
                let mut dims = first_op_shape.dims.clone();
                let c_dim = bundle.attrs.concat_dim;
                let mut total_extent: i64 = 0;
                for op_slot in &bundle.operand_slots {
                    let ext = slot_shapes
                        .get(op_slot)
                        .and_then(|s| s.dims.get(c_dim).copied())
                        .unwrap_or(1);
                    total_extent = total_extent.saturating_add(ext);
                }
                dims.get_mut(c_dim).into_iter().for_each(|d_mut| {
                    *d_mut = total_extent.max(*d_mut);
                });
                let rank = dims.len();
                Shape {
                    element_type: first_op_shape.element_type,
                    dims,
                    dynamic_dims: vec![false; rank],
                    layout: MemoryLayout::default_tpu_tiled(rank),
                }
            }
            TpuOpCode::ReduceSumF32 | TpuOpCode::ReduceMax | TpuOpCode::ReduceMin => {
                Self::reduced_axis_shape(first_op_shape, &bundle.attrs.reduce_dims)
            }
            TpuOpCode::And | TpuOpCode::Or => {
                if bundle.attrs.reduce_dims.is_empty() {
                    first_op_shape.clone()
                } else {
                    Self::reduced_axis_shape(first_op_shape, &bundle.attrs.reduce_dims)
                }
            }
            TpuOpCode::Convolution => {
                let rhs_op_shape = bundle
                    .operand_slots
                    .get(1)
                    .and_then(|s| slot_shapes.get(s))
                    .unwrap_or(first_op_shape);
                let rank = first_op_shape.rank();
                let spatial_rank = rank.saturating_sub(2);
                let b_groups = i64::try_from(bundle.attrs.batch_group_count.max(1)).unwrap_or(1);
                let batch = (first_op_shape.dims.first().copied().unwrap_or(1) / b_groups).max(1);
                let mut dims = Vec::with_capacity(rank.max(1));
                dims.push(batch);
                for s in 0..spatial_rank {
                    let in_d =
                        usize::try_from(first_op_shape.dims.get(s + 1).copied().unwrap_or(1))
                            .unwrap_or(1)
                            .max(1);
                    let k_d = usize::try_from(rhs_op_shape.dims.get(s).copied().unwrap_or(1))
                        .unwrap_or(1)
                        .max(1);
                    let stride = bundle
                        .attrs
                        .window_strides
                        .get(s)
                        .copied()
                        .unwrap_or(1)
                        .max(1);
                    let p_low = bundle.attrs.pad_edge_low.get(s).copied().unwrap_or(0);
                    let p_high = bundle.attrs.pad_edge_high.get(s).copied().unwrap_or(0);
                    let l_dil = bundle
                        .attrs
                        .lhs_dilation
                        .get(s)
                        .copied()
                        .unwrap_or(1)
                        .max(1);
                    let r_dil = bundle
                        .attrs
                        .rhs_dilation
                        .get(s)
                        .copied()
                        .unwrap_or(1)
                        .max(1);
                    let eff_in = (in_d - 1) * l_dil + 1 + p_low + p_high;
                    let eff_k = (k_d - 1) * r_dil + 1;
                    let out_d = eff_in.saturating_sub(eff_k) / stride + 1;
                    dims.push(i64::try_from(out_d.max(1)).unwrap_or(1));
                }
                dims.push(
                    rhs_op_shape
                        .dims
                        .get(rank.saturating_sub(1))
                        .copied()
                        .unwrap_or(1),
                );
                let out_rank = dims.len();
                Shape {
                    element_type: first_op_shape.element_type,
                    dims,
                    dynamic_dims: vec![false; out_rank],
                    layout: MemoryLayout::default_tpu_tiled(out_rank),
                }
            }
            TpuOpCode::Gather => {
                let dims: Vec<i64> = bundle
                    .attrs
                    .gather_slice_sizes
                    .iter()
                    .enumerate()
                    .filter(|(ax, _)| !bundle.attrs.collapsed_slice_dims.contains(ax))
                    .map(|(_, &sz)| i64::try_from(sz.max(1)).unwrap_or(1))
                    .collect();
                let rank = dims.len().max(1);
                Shape {
                    element_type: first_op_shape.element_type,
                    dims,
                    dynamic_dims: vec![false; rank],
                    layout: MemoryLayout::default_tpu_tiled(rank),
                }
            }
            TpuOpCode::DiagonalExtract => {
                let d0 = first_op_shape.dims.first().copied().unwrap_or(1);
                let d1 = first_op_shape.dims.get(1).copied().unwrap_or(d0);
                Shape {
                    element_type: first_op_shape.element_type,
                    dims: vec![d0.min(d1).max(1)],
                    dynamic_dims: vec![false],
                    layout: MemoryLayout::default_tpu_tiled(1),
                }
            }
            TpuOpCode::TraceSum => Shape {
                element_type: first_op_shape.element_type,
                dims: Vec::new(),
                dynamic_dims: Vec::new(),
                layout: MemoryLayout::default_tpu_tiled(0),
            },
            TpuOpCode::OuterProductF32 => {
                let rhs_op_shape = bundle
                    .operand_slots
                    .get(1)
                    .and_then(|s| slot_shapes.get(s))
                    .unwrap_or(first_op_shape);
                let m = first_op_shape.dims.first().copied().unwrap_or(1).max(1);
                let n = rhs_op_shape.dims.first().copied().unwrap_or(1).max(1);
                Shape {
                    element_type: first_op_shape.element_type,
                    dims: vec![m, n],
                    dynamic_dims: vec![false, false],
                    layout: MemoryLayout::default_tpu_tiled(2),
                }
            }
            TpuOpCode::CompareEq
            | TpuOpCode::CompareLt
            | TpuOpCode::CompareGt
            | TpuOpCode::IsFinite => Shape {
                element_type: ElementType::Pred,
                dims: first_op_shape.dims.clone(),
                dynamic_dims: first_op_shape.dynamic_dims.clone(),
                layout: first_op_shape.layout.clone(),
            },
            _ => first_op_shape.clone(),
        }
    }

    /// Pass 1: HLO verification and per-instruction shape inference across parameter, bundle, and output shapes.
    #[allow(clippy::or_fun_call)]
    pub fn pass_hlo_verification_and_shape_inference(&mut self) {
        self.memory_stats.generated_code_size_in_bytes =
            self.memory_stats.generated_code_size_in_bytes.max(256);
        let fallback_shape = self.output_shapes.first().cloned().unwrap_or(Shape {
            element_type: ElementType::F32,
            dims: vec![4],
            dynamic_dims: vec![false],
            layout: MemoryLayout::default_tpu_tiled(1),
        });
        let mut slot_shapes: std::collections::BTreeMap<usize, Shape> =
            std::collections::BTreeMap::new();
        for (idx, sh) in self.parameter_shapes.iter().enumerate() {
            slot_shapes.insert(idx, sh.clone());
        }
        for bundle in &mut self.instruction_bundles {
            if bundle.attrs.input_shapes.len() < bundle.operand_slots.len() {
                bundle.attrs.input_shapes = bundle
                    .operand_slots
                    .iter()
                    .filter_map(|s| slot_shapes.get(s).cloned())
                    .collect();
            }
            let inferred = Self::infer_bundle_output_shape(bundle, &slot_shapes, &fallback_shape);
            let final_out = bundle.attrs.output_shape.clone().unwrap_or(inferred);
            slot_shapes.insert(bundle.output_slot, final_out.clone());
            for (off, ex_sh) in bundle.attrs.extra_output_shapes.iter().enumerate() {
                slot_shapes.insert(bundle.output_slot + 1 + off, ex_sh.clone());
            }
            bundle.attrs.output_shape = Some(final_out);
        }
        let mut arg_bytes: i64 = 0;
        for sh in &self.parameter_shapes {
            let sz = i64::try_from(sh.unpadded_byte_size().0.max(256)).unwrap_or(256);
            arg_bytes = arg_bytes.saturating_add(sz);
        }
        let mut out_bytes: i64 = 0;
        for sh in &self.output_shapes {
            let sz = i64::try_from(sh.unpadded_byte_size().0.max(256)).unwrap_or(256);
            out_bytes = out_bytes.saturating_add(sz);
        }
        self.memory_stats.argument_size_in_bytes = arg_bytes;
        self.memory_stats.output_size_in_bytes = out_bytes;
    }

    /// Infers the [`ParsedShardingSpec`] produced by a `DotGeneralF32` bundle from its operand specs.
    ///
    /// # Arguments
    ///
    /// * `bundle` - `DotGeneralF32` [`TpuInstructionBundle`].
    /// * `s0` - LHS operand [`ParsedShardingSpec`].
    /// * `s1` - RHS operand [`ParsedShardingSpec`].
    /// * `num_partitions` - Total SPMD partition count.
    pub(super) fn infer_dot_bundle_sharding_spec(
        bundle: &TpuInstructionBundle,
        s0: &ParsedShardingSpec,
        s1: &ParsedShardingSpec,
        num_partitions: usize,
    ) -> ParsedShardingSpec {
        let l_free_ax = (0..2)
            .find(|d| !bundle.attrs.dot_lhs_contracting_dims.contains(d))
            .unwrap_or(0);
        let r_free_ax = (0..2)
            .find(|d| !bundle.attrs.dot_rhs_contracting_dims.contains(d))
            .unwrap_or(1);
        let m_f = if s0.is_replicated {
            1
        } else {
            s0.tile_factors.get(l_free_ax).copied().unwrap_or(1)
        };
        let n_f = if s1.is_replicated {
            1
        } else {
            s1.tile_factors.get(r_free_ax).copied().unwrap_or(1)
        };
        let dot_raw = if m_f == 1 && n_f == 1 {
            String::from("{replicated}")
        } else if m_f.saturating_mul(n_f) == num_partitions {
            format!("{{devices=[{m_f},{n_f}]<=[{num_partitions}]}}")
        } else {
            let rep = (num_partitions / m_f.saturating_mul(n_f).max(1)).max(1);
            format!("{{devices=[{m_f},{n_f},{rep}]<=[{num_partitions}] last_tile_dim_replicate}}")
        };
        ParsedShardingSpec::from_str_with_partitions(&dot_raw, num_partitions)
    }

    /// Propagates explicit per-parameter / per-result GSPMD & Shardy shardings and updates local
    /// output shard shapes when `explicit_parameter_shardings` are present on `self`.
    #[allow(clippy::too_many_lines)]
    pub(crate) fn propagate_explicit_gspmd_shardings(&mut self) {
        let param_specs: Vec<ParsedShardingSpec> = (0..self.parameter_shapes.len())
            .map(|p_idx| {
                let raw = self
                    .explicit_parameter_shardings
                    .get(p_idx)
                    .and_then(Option::as_deref)
                    .unwrap_or("{replicated}");
                ParsedShardingSpec::from_str_with_partitions(raw, self.num_partitions)
            })
            .collect();
        self.parameter_shardings = param_specs
            .iter()
            .map(ParsedShardingSpec::to_op_sharding_proto)
            .collect();

        let mut slot_specs: std::collections::BTreeMap<usize, ParsedShardingSpec> =
            std::collections::BTreeMap::new();
        for (p_idx, spec) in param_specs.iter().enumerate() {
            slot_specs.insert(p_idx, spec.clone());
        }
        for bundle in &self.instruction_bundles {
            if bundle.opcode == TpuOpCode::DotGeneralF32 {
                let s0_opt = bundle.operand_slots.first().and_then(|s| slot_specs.get(s));
                let s1_opt = bundle.operand_slots.get(1).and_then(|s| slot_specs.get(s));
                if let (Some(s0), Some(s1)) = (s0_opt, s1_opt) {
                    slot_specs.insert(
                        bundle.output_slot,
                        Self::infer_dot_bundle_sharding_spec(bundle, s0, s1, self.num_partitions),
                    );
                }
            } else if bundle.attrs.custom_call_target == "SPMDShardToFullShape"
                && !bundle.attrs.sharding_spec.is_empty()
            {
                let in_elems = bundle
                    .attrs
                    .input_shapes
                    .first()
                    .map_or(0, Shape::element_count);
                let out_elems = bundle
                    .attrs
                    .output_shape
                    .as_ref()
                    .map_or(0, Shape::element_count);
                let spec_str = if in_elems > 0 && out_elems > in_elems {
                    "{replicated}"
                } else {
                    bundle.attrs.sharding_spec.as_str()
                };
                slot_specs.insert(
                    bundle.output_slot,
                    ParsedShardingSpec::from_str_with_partitions(spec_str, self.num_partitions),
                );
            } else if let Some(in_spec) = bundle
                .operand_slots
                .first()
                .and_then(|s| slot_specs.get(s))
                .cloned()
            {
                slot_specs.insert(bundle.output_slot, in_spec);
            }
        }

        let mut out_protos = Vec::with_capacity(self.output_shapes.len());
        for (out_idx, dst_sh) in self.output_shapes.iter_mut().enumerate() {
            let explicit_raw = self
                .explicit_output_shardings
                .get(out_idx)
                .and_then(Option::as_deref);
            let out_slot = self.output_slots.get(out_idx).copied().unwrap_or(0);
            let fallback_glob = dst_sh.clone();
            let glob_sh = self
                .global_output_shapes
                .get(out_idx)
                .unwrap_or(&fallback_glob);
            let direct_spmd_out = self.instruction_bundles.iter().find(|b| {
                b.output_slot == out_slot
                    && b.attrs.custom_call_target == "SPMDShardToFullShape"
                    && !b.attrs.sharding_spec.is_empty()
            });
            let out_spec = if let Some(raw) = explicit_raw {
                ParsedShardingSpec::from_str_with_partitions(raw, self.num_partitions)
            } else if let Some(spmd_b) = direct_spmd_out {
                ParsedShardingSpec::from_str_with_partitions(
                    &spmd_b.attrs.sharding_spec,
                    self.num_partitions,
                )
            } else if let Some(s_spec) = slot_specs.get(&out_slot)
                && (s_spec.is_replicated
                    || s_spec
                        .tile_factors
                        .len()
                        .saturating_sub(usize::from(s_spec.replicate_on_last_tile_dim))
                        == dst_sh.rank())
            {
                s_spec.clone()
            } else if let Some((match_idx, _)) = self
                .global_parameter_shapes
                .iter()
                .enumerate()
                .find(|(_, p_sh)| p_sh.dims == glob_sh.dims)
            {
                let fallback_spec = ParsedShardingSpec::from_str_with_partitions(
                    "{replicated}",
                    self.num_partitions,
                );
                param_specs.get(match_idx).unwrap_or(&fallback_spec).clone()
            } else if dst_sh.rank() == 1 && param_specs.first().is_some_and(|s| !s.is_replicated) {
                ParsedShardingSpec::from_str_with_partitions(
                    &format!(
                        "{{devices=[{}]<=[{}]}}",
                        self.num_partitions, self.num_partitions
                    ),
                    self.num_partitions,
                )
            } else {
                ParsedShardingSpec::from_str_with_partitions("{replicated}", self.num_partitions)
            };
            *dst_sh = out_spec.partition_shape(glob_sh);
            out_protos.push(out_spec.to_op_sharding_proto());
            let out_consumed_in_graph = self.instruction_bundles.iter().any(|b| {
                !matches!(b.opcode, TpuOpCode::OutboundDma | TpuOpCode::WaitDma)
                    && b.operand_slots.contains(&out_slot)
            });
            if !out_consumed_in_graph
                && let Some(s2f_idx) = self.instruction_bundles.iter().rposition(|b| {
                    b.output_slot == out_slot
                        && b.attrs.custom_call_target == "SPMDShardToFullShape"
                        && !b.attrs.sharding_spec.is_empty()
                })
            {
                let src_bytes_opt = self.instruction_bundles.get(s2f_idx).and_then(|s2f_b| {
                    let s2f_spec = ParsedShardingSpec::from_str_with_partitions(
                        &s2f_b.attrs.sharding_spec,
                        self.num_partitions,
                    );
                    if s2f_spec.canonical_key != out_spec.canonical_key {
                        return None;
                    }
                    s2f_b
                        .attrs
                        .input_shapes
                        .first()
                        .map(|sh| sh.unpadded_byte_size().0)
                        .or_else(|| {
                            let src_s = *s2f_b.operand_slots.first()?;
                            self.instruction_bundles
                                .get(..s2f_idx)?
                                .iter()
                                .rev()
                                .find(|pb| pb.output_slot == src_s)
                                .and_then(|pb| pb.attrs.output_shape.as_ref())
                                .map(|sh| sh.unpadded_byte_size().0)
                        })
                });
                if src_bytes_opt == Some(dst_sh.unpadded_byte_size().0) {
                    for s2f_mut in self.instruction_bundles.iter_mut().skip(s2f_idx).take(1) {
                        s2f_mut.attrs.output_shape = Some(dst_sh.clone());
                    }
                }
            }
        }
        self.output_shardings = out_protos;
    }

    /// Pass 2: Bidirectional SPMD and Shardy (`sdy`) sharding propagation across replicas and partitions.
    pub fn pass_spmd_sharding_propagation(&mut self) {
        self.num_replicas = self.num_replicas.max(1);
        self.num_partitions = self.num_partitions.max(1);
        self.parameter_memory_kinds
            .resize(self.parameter_shapes.len(), MemoryKind::DeviceHbm);
        self.output_memory_kinds
            .resize(self.output_shapes.len(), MemoryKind::DeviceHbm);

        if self.num_partitions > 1
            && (!self.explicit_parameter_shardings.is_empty()
                || !self.explicit_output_shardings.is_empty())
        {
            self.propagate_explicit_gspmd_shardings();
            return;
        }

        if self.num_partitions <= 1
            && self.mosaic_metadata.sharding.is_empty()
            && self.instruction_bundles.iter().all(|b| {
                b.attrs.sharding_spec.is_empty()
                    && b.attrs.custom_call_target != "SPMDShardToFullShape"
            })
        {
            self.parameter_shardings.resize(
                self.parameter_shapes.len(),
                crate::proto::OpShardingProto::default(),
            );
            self.output_shardings.resize(
                self.output_shapes.len(),
                crate::proto::OpShardingProto::default(),
            );
            return;
        }

        if self.num_partitions > 1 && !self.mosaic_metadata.sharding.is_empty() {
            let default_sharding = self.mosaic_metadata.sharding.clone();
            for bundle in &mut self.instruction_bundles {
                if bundle.attrs.sharding_spec.is_empty() {
                    bundle.attrs.sharding_spec.clone_from(&default_sharding);
                }
            }
        }
        let mut slot_sharding: std::collections::BTreeMap<usize, String> =
            std::collections::BTreeMap::new();
        for bundle in self.instruction_bundles.iter().rev() {
            if !bundle.attrs.sharding_spec.is_empty()
                && !bundle.attrs.sharding_spec.contains("manual")
            {
                for &op_slot in &bundle.operand_slots {
                    slot_sharding.insert(op_slot, bundle.attrs.sharding_spec.clone());
                }
            }
        }
        for bundle in &mut self.instruction_bundles {
            if bundle.attrs.sharding_spec.is_empty() {
                bundle.attrs.sharding_spec = slot_sharding
                    .get(&bundle.output_slot)
                    .cloned()
                    .unwrap_or_default();
            }
        }
        self.parameter_shardings = (0..self.parameter_shapes.len())
            .map(|p_idx| {
                let raw = slot_sharding
                    .get(&p_idx)
                    .map_or(self.mosaic_metadata.sharding.as_str(), String::as_str);
                ParsedShardingSpec::from_str_with_partitions(raw, self.num_partitions)
                    .to_op_sharding_proto()
            })
            .collect();
        self.sync_non_explicit_spmd_live_outputs();
        self.output_shardings = self
            .output_slots
            .iter()
            .take(self.output_shapes.len())
            .map(|&out_slot| {
                let raw = self
                    .instruction_bundles
                    .iter()
                    .find(|b| b.output_slot == out_slot && !b.attrs.sharding_spec.is_empty())
                    .map_or(self.mosaic_metadata.sharding.as_str(), |b| {
                        b.attrs.sharding_spec.as_str()
                    });
                ParsedShardingSpec::from_str_with_partitions(raw, self.num_partitions)
                    .to_op_sharding_proto()
            })
            .collect();
        self.output_shardings.resize(
            self.output_shapes.len(),
            crate::proto::OpShardingProto::default(),
        );
    }

    /// Synchronizes per-device `output_shapes` and live-out `SPMDShardToFullShape` bundle shapes when sharding specs are attached to in-graph `CustomCall` ops rather than
    ///
    /// function headers.
    pub(super) fn sync_non_explicit_spmd_live_outputs(&mut self) {
        for (out_idx, &out_slot) in self.output_slots.iter().enumerate() {
            let out_consumed_in_graph = self.instruction_bundles.iter().any(|b| {
                !matches!(b.opcode, TpuOpCode::OutboundDma | TpuOpCode::WaitDma)
                    && b.operand_slots.contains(&out_slot)
            });
            if let Some(s2f_idx) = self.instruction_bundles.iter().rposition(|b| {
                b.output_slot == out_slot && b.attrs.custom_call_target == "SPMDShardToFullShape"
            }) {
                let prod_elems = self
                    .instruction_bundles
                    .get(s2f_idx)
                    .and_then(|spmd_b| {
                        spmd_b
                            .attrs
                            .input_shapes
                            .first()
                            .map(Shape::element_count)
                            .filter(|&c| c > 0)
                            .or_else(|| {
                                let src_s = *spmd_b.operand_slots.first()?;
                                self.instruction_bundles
                                    .get(..s2f_idx)?
                                    .iter()
                                    .rev()
                                    .find(|pb| pb.output_slot == src_s)
                                    .and_then(|pb| pb.attrs.output_shape.as_ref())
                                    .map(Shape::element_count)
                            })
                    })
                    .unwrap_or(0);
                if let Some(local_sh) = self
                    .instruction_bundles
                    .get(s2f_idx)
                    .and_then(|b| b.attrs.output_shape.clone())
                    && let Some(dst_sh) = self.output_shapes.get_mut(out_idx)
                {
                    if prod_elems > 0 && local_sh.element_count() > prod_elems {
                        let sh_str = self
                            .instruction_bundles
                            .get(s2f_idx)
                            .map_or("", |b| b.attrs.sharding_spec.as_str());
                        let spec = ParsedShardingSpec::from_str_with_partitions(
                            sh_str,
                            self.num_partitions,
                        );
                        *dst_sh = spec.partition_shape(dst_sh);
                        if !out_consumed_in_graph && dst_sh.element_count() == prod_elems {
                            for s2f_mut in self.instruction_bundles.iter_mut().skip(s2f_idx).take(1)
                            {
                                s2f_mut.attrs.output_shape = Some(dst_sh.clone());
                            }
                        }
                    } else {
                        dst_sh.clone_from(&local_sh);
                    }
                }
            }
        }
    }

    /// Pass 3b (`spmd_partitioning`): Normalizes SPMD replica/partition counts, partitions local shard shapes for explicit Shardy (`sdy`) / `OpSharding` tile specs,
    ///
    /// and automatically synthesizes `AllReduceSumF32`, `ReduceScatter`, `AllGather`, `AllToAll`, or `CollectivePermute` collective bundles when GSPMD / Shardy sharded contractions or resharding transitions occur.
    #[allow(clippy::too_many_lines)]
    pub fn pass_spmd_partitioning(&mut self) {
        self.num_replicas = self.num_replicas.max(1);
        self.num_partitions = self.num_partitions.max(1);
        if self.num_partitions <= 1
            || !self.explicit_parameter_shardings.is_empty()
            || !self.explicit_output_shardings.is_empty()
            || self.instruction_bundles.iter().any(|b| {
                matches!(
                    b.attrs.custom_call_target.as_str(),
                    "SPMDFullToShardShape"
                        | "SPMDShardToFullShape"
                        | "xla.sdy.GlobalToLocalShape"
                        | "xla.sdy.LocalToGlobalShape"
                )
            })
        {
            return;
        }
        let mut slot_shardings: std::collections::BTreeMap<usize, ParsedShardingSpec> =
            std::collections::BTreeMap::new();
        let mut updated = Vec::with_capacity(self.instruction_bundles.len() * 2);
        for mut bundle in self.instruction_bundles.drain(..) {
            let sharding = bundle.attrs.sharding_spec.clone();
            let parsed_spec =
                ParsedShardingSpec::from_str_with_partitions(&sharding, self.num_partitions);

            for &op_slot in &bundle.operand_slots {
                if let Some(prev_spec) = slot_shardings.get(&op_slot)
                    && prev_spec.canonical_key != parsed_spec.canonical_key
                {
                    let pc = u32::try_from(updated.len()).unwrap_or(0);
                    updated.push(TpuInstructionBundle {
                        pc_offset: pc,
                        opcode: TpuOpCode::CollectivePermute,
                        operand_slots: vec![op_slot],
                        output_slot: op_slot,
                        sync_flag_id: pc + 1,
                        attrs: InstructionAttrs {
                            input_shapes: bundle.attrs.input_shapes.clone(),
                            output_shape: bundle.attrs.input_shapes.first().cloned(),
                            sharding_spec: sharding.clone(),
                            ..InstructionAttrs::default()
                        },
                    });
                }
            }

            bundle.attrs.output_shape.iter().for_each(|out_sh| {
                let local_sh = parsed_spec.partition_shape(out_sh);
                let local_bytes =
                    i64::try_from(local_sh.unpadded_byte_size().0.max(256)).unwrap_or(256);
                self.memory_stats.temp_size_in_bytes =
                    self.memory_stats.temp_size_in_bytes.max(local_bytes);
            });

            let is_contraction = matches!(
                bundle.opcode,
                TpuOpCode::DotGeneralF32 | TpuOpCode::Convolution
            );
            let has_contracting_axis = !bundle.attrs.dot_lhs_contracting_dims.is_empty()
                || !bundle.attrs.dot_rhs_contracting_dims.is_empty();
            let out_slot = bundle.output_slot;
            let out_shape = bundle.attrs.output_shape.clone();
            if !sharding.is_empty() {
                slot_shardings.insert(out_slot, parsed_spec);
            }
            let pc_cur = u32::try_from(updated.len()).unwrap_or(0);
            bundle.pc_offset = pc_cur;
            updated.push(bundle);

            if is_contraction && (!sharding.is_empty() || has_contracting_axis) {
                let coll_op = if sharding.contains("reduce_scatter") {
                    TpuOpCode::ReduceScatter
                } else if sharding.contains("all_gather") {
                    TpuOpCode::AllGather
                } else if sharding.contains("all_to_all") {
                    TpuOpCode::AllToAll
                } else {
                    TpuOpCode::AllReduceSumF32
                };
                let pc = u32::try_from(updated.len()).unwrap_or(0);
                updated.push(TpuInstructionBundle {
                    pc_offset: pc,
                    opcode: coll_op,
                    operand_slots: vec![out_slot],
                    output_slot: out_slot,
                    sync_flag_id: pc + 1,
                    attrs: InstructionAttrs {
                        input_shapes: out_shape.clone().into_iter().collect(),
                        output_shape: out_shape,
                        sharding_spec: sharding,
                        ..InstructionAttrs::default()
                    },
                });
            }
        }
        self.instruction_bundles = updated;
    }

    /// Pass 3: TPU `(8, 128)` matrix sublane layout assignment and sub-packing tiling across
    /// entry parameters, intermediate instruction bundles, and live-out results.
    pub fn pass_tpu_layout_assignment_and_tiling(&mut self) {
        for sh in &mut self.parameter_shapes {
            sh.layout = MemoryLayout::default_tpu_tiled_for_type(sh.dims.len(), sh.element_type);
        }
        for sh in &mut self.output_shapes {
            sh.layout = MemoryLayout::default_tpu_tiled_for_type(sh.dims.len(), sh.element_type);
        }
        for sh in &mut self.global_parameter_shapes {
            sh.layout = MemoryLayout::default_tpu_tiled_for_type(sh.dims.len(), sh.element_type);
        }
        for sh in &mut self.global_output_shapes {
            sh.layout = MemoryLayout::default_tpu_tiled_for_type(sh.dims.len(), sh.element_type);
        }
        for bundle in &mut self.instruction_bundles {
            for in_sh in &mut bundle.attrs.input_shapes {
                in_sh.layout =
                    MemoryLayout::default_tpu_tiled_for_type(in_sh.dims.len(), in_sh.element_type);
            }
            let _ = bundle.attrs.output_shape.as_mut().map(|out_sh| {
                out_sh.layout = MemoryLayout::default_tpu_tiled_for_type(
                    out_sh.dims.len(),
                    out_sh.element_type,
                );
            });
        }
    }

    /// Pass 4: HLO operator fusion across producer-consumer instruction bundles, `FP8` producer converts, `SlicedDiagonalDot`,
    ///
    /// and `FlashAttention` (`Q @ K^T -> Exp -> ReduceSum -> Div -> @ V`) patterns.
    pub fn pass_hlo_operator_fusion(&mut self) {
        let cfg = crate::config::resolved_global_init_config();
        self.pass_hlo_operator_fusion_with_config(&cfg);
    }

    /// Executes Pass 4 HLO operator fusion under an explicit [`crate::config::TpuInitConfig`].
    ///
    /// # Arguments
    ///
    /// * `cfg` - Active compiler initialization configuration controlling dead-output elision and VMEM limits.
    #[allow(clippy::too_many_lines)]
    pub fn pass_hlo_operator_fusion_with_config(&mut self, cfg: &crate::config::TpuInitConfig) {
        let mut has_dot_or_conv = false;
        let mut has_custom_call = false;
        let mut has_scatter_or_gather = false;
        let mut has_broadcast = false;
        let mut has_bf16 = false;
        for b in &self.instruction_bundles {
            if b.attrs
                .output_shape
                .as_ref()
                .is_some_and(|s| s.element_type == ElementType::Bf16)
            {
                has_bf16 = true;
            }
            match b.opcode {
                TpuOpCode::DotGeneralF32
                | TpuOpCode::Convolution
                | TpuOpCode::SlicedDiagonalDot => has_dot_or_conv = true,
                TpuOpCode::CustomCall => has_custom_call = true,
                TpuOpCode::Scatter | TpuOpCode::Gather => has_scatter_or_gather = true,
                TpuOpCode::BroadcastInDim => has_broadcast = true,
                _ => {}
            }
        }
        if has_dot_or_conv || has_custom_call {
            let _ = middle_end::fuse_ironwood_mx_block_scaled_dot_general(
                &mut self.instruction_bundles,
                &self.output_slots,
            );
        }
        let fp8_and_diag_count = if has_dot_or_conv || has_custom_call || has_bf16 {
            middle_end::fuse_fp8_converts_and_sliced_diagonal_dots(
                &mut self.instruction_bundles,
                &self.output_slots,
                !cfg.disable_dead_output_elision(),
                cfg.generation,
            )
            .saturating_add(if has_dot_or_conv || has_custom_call {
                middle_end::fold_narrow_precision_casts_into_dot_general(
                    &mut self.instruction_bundles,
                    &self.output_slots,
                )
            } else {
                0
            })
        } else {
            0
        };
        let flash_fused_ops = if has_dot_or_conv || has_custom_call {
            let flash_rep = FlashAttentionPatternFusionPass.fuse_instruction_bundles(
                &mut self.instruction_bundles,
                &self.output_slots,
                cfg.xla_tpu_scoped_vmem_limit_kib,
            );
            if flash_rep.fused_attention_ops > 0 {
                crate::runtime_state::global_shared_runtime_state().record_flash_attention_fusions(
                    u64::try_from(flash_rep.fused_attention_ops).unwrap_or(1),
                );
            }
            flash_rep.fused_attention_ops
        } else {
            0
        };
        if has_scatter_or_gather || has_custom_call {
            let sc_rep = middle_end::SparseCoreEmbeddingUpdateFusionPass
                .fuse_instruction_bundles(&mut self.instruction_bundles, &self.output_slots);
            if sc_rep.fused_updates > 0 {
                crate::runtime_state::global_shared_runtime_state()
                    .record_sparsecore_embedding_fusions(
                        u64::try_from(sc_rep.fused_updates).unwrap_or(1),
                    );
            }
        }
        let has_flash_attn_seq = has_dot_or_conv
            && self.instruction_bundles.windows(5).any(|w| {
                let ops = [
                    w.first().map(|b| b.opcode),
                    w.get(1).map(|b| b.opcode),
                    w.get(2).map(|b| b.opcode),
                    w.get(3).map(|b| b.opcode),
                    w.get(4).map(|b| b.opcode),
                ];
                ops == [
                    Some(TpuOpCode::DotGeneralF32),
                    Some(TpuOpCode::ExpF32),
                    Some(TpuOpCode::ReduceSumF32),
                    Some(TpuOpCode::DivF32),
                    Some(TpuOpCode::DotGeneralF32),
                ]
            });
        if has_flash_attn_seq {
            for bundle in &mut self.instruction_bundles {
                if bundle.opcode == TpuOpCode::DotGeneralF32 {
                    bundle.attrs.custom_call_target =
                        String::from("tpu.flash_attention_vmem_fused");
                }
            }
        }
        if has_dot_or_conv {
            let next_info: Vec<Option<TpuOpCode>> = self
                .instruction_bundles
                .iter()
                .skip(1)
                .map(|b| Some(b.opcode))
                .chain(std::iter::once(None))
                .collect();
            for (idx, (bundle, next_opt)) in self
                .instruction_bundles
                .iter_mut()
                .zip(next_info)
                .enumerate()
            {
                if matches!(
                    bundle.opcode,
                    TpuOpCode::DotGeneralF32 | TpuOpCode::Convolution
                ) && let Some(ep_op) = next_opt
                {
                    bundle.attrs.fused_epilogue_op = Some(ep_op);
                }
                bundle.pc_offset = u32::try_from(idx).unwrap_or(0);
            }
        } else {
            for (idx, bundle) in self.instruction_bundles.iter_mut().enumerate() {
                bundle.pc_offset = u32::try_from(idx).unwrap_or(0);
            }
        }
        let slice_pushdowns = if !has_dot_or_conv || cfg.disable_dead_output_elision() {
            0
        } else {
            middle_end::pushdown_rank2_dot_prefix_slices(
                &mut self.instruction_bundles,
                &self.output_slots,
            )
        };
        let splat_forwarded = if has_broadcast {
            Self::forward_scalar_splat_broadcasts(&mut self.instruction_bundles, &self.output_slots)
        } else {
            0
        };
        let fused_count = middle_end::fuse_elementwise_dags_in_bundles(
            &mut self.instruction_bundles,
            &self.output_slots,
        );
        if fp8_and_diag_count > 0
            || flash_fused_ops > 0
            || fused_count > 0
            || splat_forwarded > 0
            || slice_pushdowns > 0
        {
            self.opcode = self
                .instruction_bundles
                .last()
                .map_or(self.opcode, |b| b.opcode);
        }
    }

    /// Forwards `1`-element scalar-splat [`TpuOpCode::BroadcastInDim`] producers (`F32`, `S32`, `U32`, `Pred`) directly into elementwise binary, comparison,
    ///
    /// and `Select`/`Clamp` consumers whenever at least one sibling operand preserves the full output element count, then prunes any dead `BroadcastInDim` bundles.
    ///
    /// # Arguments
    ///
    /// * `bundles` - Mutable lowered [`TpuInstructionBundle`] stream.
    /// * `output_slots` - Live-out program output slots that must remain materialized.
    #[allow(clippy::too_many_lines)]
    pub(super) fn forward_scalar_splat_broadcasts(
        bundles: &mut Vec<TpuInstructionBundle>,
        output_slots: &[usize],
    ) -> usize {
        let mut splat_defs: std::collections::BTreeMap<usize, (usize, Shape, usize)> =
            std::collections::BTreeMap::new();
        for b in bundles.iter() {
            if b.opcode == TpuOpCode::BroadcastInDim
                && let Some(&src_slot) = b.operand_slots.first()
                && let (Some(in_sh), Some(out_sh)) =
                    (b.attrs.input_shapes.first(), b.attrs.output_shape.as_ref())
                && in_sh.element_type == out_sh.element_type
                && matches!(
                    in_sh.element_type,
                    ElementType::F32 | ElementType::S32 | ElementType::U32 | ElementType::Pred
                )
                && in_sh.element_count() == 1
                && out_sh.element_count() > 1
            {
                splat_defs.insert(
                    b.output_slot,
                    (src_slot, in_sh.clone(), out_sh.element_count()),
                );
            }
        }
        if splat_defs.is_empty() {
            return 0;
        }

        let mut forwarded = 0_usize;
        for b in bundles.iter_mut() {
            let supports_splat = matches!(
                b.opcode,
                TpuOpCode::AddF32
                    | TpuOpCode::AddS32
                    | TpuOpCode::SubF32
                    | TpuOpCode::MulF32
                    | TpuOpCode::DivF32
                    | TpuOpCode::Rem
                    | TpuOpCode::MaxF32
                    | TpuOpCode::MinF32
                    | TpuOpCode::And
                    | TpuOpCode::Or
                    | TpuOpCode::XorBytes
                    | TpuOpCode::ShiftLeft
                    | TpuOpCode::ShiftRightLogical
                    | TpuOpCode::ShiftRightArithmetic
                    | TpuOpCode::CompareEq
                    | TpuOpCode::CompareLt
                    | TpuOpCode::CompareGt
                    | TpuOpCode::Select
                    | TpuOpCode::Clamp
            );
            if !supports_splat || b.attrs.input_shapes.len() != b.operand_slots.len() {
                continue;
            }
            let out_elems = b
                .attrs
                .output_shape
                .as_ref()
                .map_or(0, Shape::element_count);
            if out_elems <= 1 {
                continue;
            }
            for idx in 0..b.operand_slots.len() {
                let op_slot = b.operand_slots.get(idx).copied().unwrap_or(usize::MAX);
                let Some((src_slot, scalar_sh, bcast_elems)) = splat_defs.get(&op_slot).cloned()
                else {
                    continue;
                };
                if bcast_elems != out_elems {
                    continue;
                }
                let other_has_full_extent = b
                    .attrs
                    .input_shapes
                    .iter()
                    .enumerate()
                    .any(|(j, sh)| j != idx && sh.element_count() == out_elems);
                if other_has_full_extent {
                    b.operand_slots
                        .get_mut(idx)
                        .into_iter()
                        .for_each(|slot_mut| *slot_mut = src_slot);
                    b.attrs
                        .input_shapes
                        .get_mut(idx)
                        .into_iter()
                        .for_each(|sh_mut| *sh_mut = scalar_sh.clone());
                    forwarded = forwarded.saturating_add(1);
                }
            }
        }
        if forwarded > 0 {
            middle_end::prune_dead_pure_bundles(bundles, output_slots);
        }
        forwarded
    }

    /// Pass 4d (`windowed_einsum_overlap`):
    ///
    /// Detects `AllGather -> DotGeneralF32` and `DotGeneralF32 -> ReduceScatter` collective-contraction pairs under SPMD partitioning (`num_partitions > 1`) and annotates them for software-pipelined ring overlap.
    pub fn pass_windowed_einsum_overlap(&mut self) {
        if self.num_partitions <= 1 {
            return;
        }
        for idx in 0..self.instruction_bundles.len().saturating_sub(1) {
            let op0 = self.instruction_bundles.get(idx).map(|b| b.opcode);
            let op1 = self.instruction_bundles.get(idx + 1).map(|b| b.opcode);
            let is_ag_dot = (u8::from(op0 == Some(TpuOpCode::AllGather))
                & u8::from(op1 == Some(TpuOpCode::DotGeneralF32)))
                != 0;
            let is_dot_rs = (u8::from(op0 == Some(TpuOpCode::DotGeneralF32))
                & u8::from(op1 == Some(TpuOpCode::ReduceScatter)))
                != 0;
            if is_ag_dot {
                for b in self.instruction_bundles.iter_mut().skip(idx + 1).take(1) {
                    b.attrs.custom_call_target = String::from("windowed_einsum_ag_dot");
                }
            } else if is_dot_rs {
                for b in self.instruction_bundles.iter_mut().skip(idx).take(1) {
                    b.attrs.custom_call_target = String::from("windowed_einsum_dot_rs");
                }
            }
        }
    }

    /// Synthesizes structured [`HloComputationProto`] fusion subcomputations (`kOutput` for `MXU` + epilogue,
    ///
    /// `kLoop` for elementwise chains) representing fused producer-consumer DAG groups in this program.
    #[must_use]
    pub fn build_fused_computations_proto(&self) -> Vec<HloComputationProto> {
        let mut fusions = Vec::new();
        for (idx, bundle) in self.instruction_bundles.iter().enumerate() {
            if let Some(ep_op) = bundle.attrs.fused_epilogue_op {
                let comp_id = i64::try_from(idx + 100).unwrap_or(100);
                fusions.push(HloComputationProto {
                    name: format!("fused_computation.{idx}"),
                    instructions: vec![
                        crate::proto::HloInstructionProto {
                            name: format!("producer.{idx}"),
                            opcode: format!("{:?}", bundle.opcode),
                            id: comp_id * 10 + 1,
                            ..crate::proto::HloInstructionProto::default()
                        },
                        crate::proto::HloInstructionProto {
                            name: format!("epilogue.{idx}"),
                            opcode: format!("{ep_op:?}"),
                            id: comp_id * 10 + 2,
                            operand_ids: vec![comp_id * 10 + 1],
                            ..crate::proto::HloInstructionProto::default()
                        },
                    ],
                    program_shape: None,
                    id: comp_id,
                    root_id: comp_id * 10 + 2,
                    is_fusion_computation: true,
                    execution_thread: String::from("main"),
                    ..HloComputationProto::default()
                });
            }
        }
        fusions
    }

    /// Splices explicit `AsyncDmaSlot` spill-store (`VmemToHbm`, `DmaOpcode::VmemToHbm`) and reload (`HbmToVmem`,
    ///
    /// `DmaOpcode::HbmToVmem`) [`LloBundle`]s into a scheduled VLIW stream whenever [`LinearScanRegisterAllocator`] reports register pressure exceeding `max_vregs`.
    ///
    /// # Arguments
    ///
    /// * `generation` - Target Cloud TPU generation.
    /// * `max_vregs` - Physical vector register limit (`e.g. 32` or `64`).
    #[must_use]
    pub fn encode_vliw_with_register_spills(
        &self,
        generation: crate::types::TpuGeneration,
        max_vregs: u8,
    ) -> (Vec<LloBundle>, LinearScanAllocationReport) {
        let intervals = self.compute_liveness_intervals();
        let base_off = intervals
            .iter()
            .map(|iv| iv.assigned_vmem_offset.saturating_add(iv.size_bytes as u64))
            .max()
            .unwrap_or(0);
        let report = LinearScanRegisterAllocator::with_max_vregs(generation, max_vregs.max(1))
            .allocate(&intervals, base_off);
        let base_stream = self.encode_vliw_program();
        let mut spliced = Vec::with_capacity(base_stream.len() + report.spill_actions.len());

        for (pc_idx, mut bundle) in base_stream.into_iter().enumerate() {
            #[allow(clippy::cast_possible_truncation)]
            let cur_pc = pc_idx as u32;
            let phys_dst = report
                .slot_to_vreg
                .get(&(bundle.vector_slots[0].dst_vreg as usize))
                .copied()
                .unwrap_or(0);
            bundle.vector_slots[0].dst_vreg = u32::from(phys_dst);
            for act in report
                .spill_actions
                .iter()
                .filter(|a| a.pc_offset == cur_pc && !a.is_reload)
            {
                let mut spill_bundle = bundle;
                spill_bundle.vector_slots[0].opcode = u16::from(TpuOpCode::Identity as u8);
                spill_bundle.vector_slots[0].dst_vreg = u32::from(act.physical_vreg);
                spill_bundle.vector_slots[0].src0_vreg = u32::from(act.physical_vreg);
                #[allow(clippy::cast_possible_truncation)]
                {
                    spill_bundle.scalar_slots[0].imm32 = act.spill_vmem_offset as u32;
                }
                spill_bundle.dma_slot.dma_opcode = crate::types::DmaOpcode::VmemToHbm.as_raw();
                spill_bundle.dma_slot.src_space = crate::types::MemorySpaceColor::Vmem.as_raw();
                spill_bundle.dma_slot.dst_space = crate::types::MemorySpaceColor::Hbm.as_raw();
                spill_bundle.bundle_flags |= 1 << 4;
                spliced.push(spill_bundle);
            }
            spliced.push(bundle);
            for act in report
                .spill_actions
                .iter()
                .filter(|a| a.pc_offset == cur_pc && a.is_reload)
            {
                let mut reload_bundle = bundle;
                reload_bundle.vector_slots[0].opcode = u16::from(TpuOpCode::Identity as u8);
                reload_bundle.vector_slots[0].dst_vreg = u32::from(act.physical_vreg);
                reload_bundle.vector_slots[0].src0_vreg = u32::from(act.physical_vreg);
                #[allow(clippy::cast_possible_truncation)]
                {
                    reload_bundle.scalar_slots[0].imm32 = act.spill_vmem_offset as u32;
                }
                reload_bundle.dma_slot.dma_opcode = crate::types::DmaOpcode::HbmToVmem.as_raw();
                reload_bundle.dma_slot.src_space = crate::types::MemorySpaceColor::Hbm.as_raw();
                reload_bundle.dma_slot.dst_space = crate::types::MemorySpaceColor::Vmem.as_raw();
                reload_bundle.bundle_flags |= 1 << 4;
                spliced.push(reload_bundle);
            }
        }
        (spliced, report)
    }
}

/// Unit tests covering single-partition in-graph sharding propagation guards.
#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod sharding_fusion_cov_tests {
    #[allow(clippy::wildcard_imports)]
    use super::*;

    /// Verifies `pass_spmd_sharding_propagation` when `num_partitions <= 1` and `mosaic_metadata.sharding`
    /// is empty, while an in-graph bundle carries a non-empty `sharding_spec`.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if initial program compilation fails.
    #[test]
    fn test_single_partition_in_graph_sharding_spec_propagation() -> LibTpuResult<()> {
        let mut prog = CompiledProgram::compile(
            "mlir",
            b"module @m { func.func @main(%x: tensor<4xf32>) -> tensor<4xf32> { return %x : tensor<4xf32> } }",
            b"",
        )?;
        prog.num_partitions = 1;
        prog.mosaic_metadata.sharding.clear();
        prog.instruction_bundles = vec![TpuInstructionBundle {
            pc_offset: 0,
            opcode: TpuOpCode::Identity,
            operand_slots: vec![0],
            output_slot: 1,
            sync_flag_id: 0,
            attrs: InstructionAttrs {
                sharding_spec: String::from("{replicated}"),
                ..InstructionAttrs::default()
            },
        }];
        prog.output_slots = vec![1];
        prog.pass_spmd_sharding_propagation();
        assert_eq!(prog.parameter_shardings.len(), 1);
        assert_eq!(prog.output_shardings.len(), 1);
        Ok(())
    }
}
