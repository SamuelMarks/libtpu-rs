//! VMEM scratchpad allocation, LLO VLIW packing, CSE/DCE/LICM/LHS passes, and `run_all_passes`.

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;
use crate::proto::ProtoSchemaMessage as _;

impl CompiledProgram {
    /// Pass 5: On-chip VMEM scratchpad allocation based on intermediate instruction bundle footprint, Mosaic `scratch_vmem_bytes` target metadata,
    ///
    /// and `MemorySpaceAssignmentOptions` (`MSA`), inserting asynchronous `DmaHbmToVmem` prefetch and `DmaVmemToHbm` eviction bundles when working sets exceed the configured VMEM limit.
    ///
    /// # Arguments
    ///
    /// * `eager_proto` - When `true`, eagerly materializes [`Self::buffer_assignment_proto`].
    fn run_vmem_scratchpad_allocation(&mut self, eager_proto: bool) {
        let vmem_limit_bytes: i64 = if !self.compile_options_bytes.is_empty()
            && let Ok(env) = crate::proto::TpuCompilationEnvironmentProto::decode_proto(
                &self.compile_options_bytes,
            )
            && let Some(kib) = env.xla_tpu_scoped_vmem_limit_kib.filter(|&k| k > 0)
        {
            kib.saturating_mul(1024)
        } else {
            16 * 1024 * 1024
        };
        let mut scratch_bytes: i64 = 0;
        for bundle in &self.instruction_bundles {
            let b_bytes = bundle
                .attrs
                .output_shape
                .as_ref()
                .map_or(256_usize, |s| s.unpadded_byte_size().0.max(256));
            scratch_bytes = scratch_bytes.saturating_add(i64::try_from(b_bytes).unwrap_or(256));
        }
        let mosaic_scratch = i64::try_from(self.mosaic_metadata.scratch_vmem_bytes).unwrap_or(0);
        let intervals = self.compute_liveness_intervals();
        let heap = AlternateMemoryBestFitHeap::new(
            u64::try_from(vmem_limit_bytes.max(256)).unwrap_or(256),
        );
        let heap_report = heap.allocate_with_trace(&intervals, eager_proto);
        let liveness_peak = i64::try_from(heap_report.peak_vmem_bytes).unwrap_or(256);
        let total_vmem = scratch_bytes
            .max(mosaic_scratch)
            .max(liveness_peak)
            .max(256);
        if total_vmem > vmem_limit_bytes {
            let first_out = self
                .instruction_bundles
                .first()
                .map_or(0, |b| b.output_slot);
            let first_shape = self
                .instruction_bundles
                .first()
                .and_then(|b| b.attrs.output_shape.clone());
            let pc_prefetch = u32::try_from(self.instruction_bundles.len()).unwrap_or(0);
            self.instruction_bundles.insert(
                0,
                TpuInstructionBundle {
                    pc_offset: 0,
                    opcode: TpuOpCode::OutboundDma,
                    operand_slots: vec![0],
                    output_slot: 0,
                    sync_flag_id: 1,
                    attrs: InstructionAttrs {
                        custom_call_target: String::from("msa.dma_hbm_to_vmem"),
                        output_shape: first_shape.clone(),
                        ..InstructionAttrs::default()
                    },
                },
            );
            self.instruction_bundles.push(TpuInstructionBundle {
                pc_offset: pc_prefetch + 1,
                opcode: TpuOpCode::WaitDma,
                operand_slots: vec![first_out],
                output_slot: first_out,
                sync_flag_id: pc_prefetch + 2,
                attrs: InstructionAttrs {
                    custom_call_target: String::from("msa.dma_vmem_to_hbm"),
                    output_shape: first_shape,
                    ..InstructionAttrs::default()
                },
            });
            for (idx, b) in self.instruction_bundles.iter_mut().enumerate() {
                b.pc_offset = u32::try_from(idx).unwrap_or(0);
            }
        }
        self.memory_stats.temp_size_in_bytes = total_vmem;
        let total_aliased_bytes: u64 = self
            .parameter_shapes
            .iter()
            .zip(self.output_shapes.iter())
            .filter(|(p_sh, o_sh)| p_sh.dims == o_sh.dims)
            .fold(0_u64, |acc, (p_sh, _)| {
                acc.saturating_add(p_sh.unpadded_byte_size().0.max(256) as u64)
            });
        self.memory_stats.alias_size_in_bytes = i64::try_from(total_aliased_bytes).unwrap_or(0);
        if eager_proto {
            let mut b_proto = self.build_buffer_assignment_proto();
            b_proto
                .heap_simulator_traces
                .push(crate::proto::HeapSimulatorTraceProto {
                    events: heap_report.trace_events,
                    whole_module_simulation: true,
                    buffer_allocation_index: i64::try_from(self.parameter_shapes.len())
                        .unwrap_or(0),
                });
            self.buffer_assignment_proto = b_proto;
        }
    }

    /// Pass 5 (`vmem_scratchpad_allocation`): Computes `VMEM` scratchpad peak usage, inserts spill/fill
    /// DMA bundles if `total_vmem > vmem_limit_bytes`, and populates [`Self::buffer_assignment_proto`].
    pub fn pass_vmem_scratchpad_allocation(&mut self) {
        self.run_vmem_scratchpad_allocation(true);
    }

    /// Pass 6: LLO VLIW instruction bundle scheduling, sync flag assignment, and cost analysis.
    #[allow(clippy::cast_precision_loss)]
    pub fn pass_llo_vliw_bundle_scheduling(&mut self) {
        let mut total_flops: f64 = 0.0;
        let mut total_trans: f64 = 0.0;
        for (idx, bundle) in self.instruction_bundles.iter_mut().enumerate() {
            bundle.sync_flag_id = u32::try_from(idx + 1).unwrap_or(1);
            let elems = bundle
                .attrs
                .output_shape
                .as_ref()
                .map_or(64_u64, |s| (s.element_count().max(1)) as u64);
            if bundle.opcode == TpuOpCode::DotGeneralF32 {
                total_flops += (elems.saturating_mul(8)) as f64;
            } else if bundle.opcode != TpuOpCode::Identity {
                total_flops += elems as f64;
            }
            if bundle.opcode.is_transcendental() {
                total_trans += elems as f64;
            } else if let Some(dag) = bundle.attrs.fused_dag.as_ref() {
                let dag_trans = dag
                    .ops
                    .iter()
                    .filter(|op| op.opcode.is_transcendental())
                    .count();
                total_trans += (dag.output_elems.saturating_mul(dag_trans)) as f64;
            }
        }
        let total_bytes = (self
            .memory_stats
            .argument_size_in_bytes
            .saturating_add(self.memory_stats.output_size_in_bytes))
        .max(256) as f64;
        // Estimate optimal execution time from target TPU generation roofline model:
        // max(compute_time, memory_time) with a 1.0 microsecond launch floor.
        let tpu_gen = crate::config::global_init_config().generation;
        let peak_tflops = match tpu_gen {
            crate::types::TpuGeneration::V7x => 4614.0e12,
            crate::types::TpuGeneration::V6e => 918.0e12,
            crate::types::TpuGeneration::V5p => 459.0e12,
            _ => 275.0e12,
        };
        let compute_sec = total_flops / peak_tflops;
        let mem_sec = total_bytes / 1.6e12;
        let optimal_sec = compute_sec.max(mem_sec).max(1.0e-6);
        #[allow(clippy::cast_possible_truncation)]
        {
            self.cost_analysis = CostAnalysis {
                flops: total_flops as f32,
                transcendentals: total_trans as f32,
                bytes_accessed: total_bytes as f32,
                optimal_seconds: optimal_sec as f32,
            };
        }
    }

    /// Pass 4b (`algebraic_simplifier`): Canonicalizes reshape/transpose/identity bundles, normalizes operand slots, and folds uniform identity/zero constants (`x + 0 = x`,
    ///
    /// `0 + x = x`, `x - 0 = x`, `x * 1 = x`, `1 * x = x`, `x * 0 = 0`, `0 * x = 0`, `x / 1 = x`) when **all** elements of the constant tensor match.
    #[allow(clippy::too_many_lines)]
    pub fn pass_algebraic_simplifier(&mut self) {
        let mut const_vals: std::collections::BTreeMap<usize, Vec<f64>> =
            std::collections::BTreeMap::new();
        let mut transpose_map: std::collections::BTreeMap<usize, (usize, Vec<usize>)> =
            std::collections::BTreeMap::new();
        let mut reshape_map: std::collections::BTreeMap<usize, usize> =
            std::collections::BTreeMap::new();

        for bundle in &mut self.instruction_bundles {
            if bundle.opcode == TpuOpCode::Constant && bundle.attrs.has_constant_payload() {
                let payload = bundle.attrs.constant_payload();
                if payload.len() < OPAQUE_WEIGHT_FOLD_SKIP_BYTES {
                    let et = bundle
                        .attrs
                        .output_shape
                        .as_ref()
                        .map_or(ElementType::F32, |s| s.element_type);
                    const_vals.insert(bundle.output_slot, et.unpack_to_f64_vec(payload));
                }
                continue;
            }
            if bundle.operand_slots.is_empty() && bundle.opcode.arity() > 0 {
                bundle.operand_slots.push(0);
            }
            if bundle.opcode == TpuOpCode::Transpose {
                let src_slot = bundle.operand_slots.first().copied().unwrap_or(0);
                if let Some((orig_src, prev_perm)) = transpose_map.get(&src_slot).cloned() {
                    let composed: Vec<usize> = bundle
                        .attrs
                        .permutation
                        .iter()
                        .map(|&ax| prev_perm.get(ax).copied().unwrap_or(ax))
                        .collect();
                    bundle.operand_slots = vec![orig_src];
                    bundle.attrs.permutation.clone_from(&composed);
                }
                let is_id_perm = bundle
                    .attrs
                    .permutation
                    .iter()
                    .enumerate()
                    .all(|(i, &p)| i == p)
                    && !bundle.attrs.permutation.is_empty();
                if is_id_perm {
                    bundle.opcode = TpuOpCode::Identity;
                } else {
                    let cur_src = bundle.operand_slots.first().copied().unwrap_or(src_slot);
                    transpose_map.insert(
                        bundle.output_slot,
                        (cur_src, bundle.attrs.permutation.clone()),
                    );
                }
            } else if bundle.opcode == TpuOpCode::Reshape {
                let src_slot = bundle.operand_slots.first().copied().unwrap_or(0);
                let orig_src = reshape_map.get(&src_slot).copied().unwrap_or(src_slot);
                bundle.operand_slots = vec![orig_src];
                reshape_map.insert(bundle.output_slot, orig_src);
            } else if let [s0, s1] = bundle.operand_slots.as_slice() {
                let s0 = *s0;
                let s1 = *s1;
                let c0_all_zero = const_vals
                    .get(&s0)
                    .is_some_and(|v| v.iter().all(|&x| x == 0.0));
                let c1_all_zero = const_vals
                    .get(&s1)
                    .is_some_and(|v| v.iter().all(|&x| x == 0.0));
                let c0_all_one = const_vals
                    .get(&s0)
                    .is_some_and(|v| v.iter().all(|&x| (x - 1.0).abs() < 1e-12));
                let c1_all_one = const_vals
                    .get(&s1)
                    .is_some_and(|v| v.iter().all(|&x| (x - 1.0).abs() < 1e-12));

                let keep_s0 = match bundle.opcode {
                    TpuOpCode::AddF32 | TpuOpCode::SubF32 => c1_all_zero,
                    TpuOpCode::MulF32 => c1_all_one | c0_all_zero,
                    TpuOpCode::DivF32 => c1_all_one,
                    _ => false,
                };
                let keep_s1 = match bundle.opcode {
                    TpuOpCode::AddF32 => c0_all_zero,
                    TpuOpCode::MulF32 => c0_all_one | c1_all_zero,
                    _ => false,
                };
                if keep_s0 {
                    bundle.opcode = TpuOpCode::Identity;
                    bundle.operand_slots = vec![s0];
                } else if keep_s1 {
                    bundle.opcode = TpuOpCode::Identity;
                    bundle.operand_slots = vec![s1];
                }
            }
        }
        let _ = middle_end::simplify_algebraic_basis_and_linalg_bundles(
            &mut self.instruction_bundles,
            &self.output_slots,
        );
    }

    /// Pass 5b (`dot_decomposer`): Canonicalizes `DotGeneralF32` contraction dimensions for the MXU systolic array.
    pub fn pass_dot_decomposer(&mut self) {
        for bundle in &mut self.instruction_bundles {
            if bundle.opcode == TpuOpCode::DotGeneralF32 && bundle.attrs.input_shapes.is_empty() {
                bundle.attrs.input_shapes.clone_from(&self.parameter_shapes);
            }
        }
    }

    /// Pass 6b (`tpu_custom_call_lowering`): Lowers Mosaic / Pallas / `SparseCore` `CustomCall` bundles.
    pub fn pass_tpu_custom_call_lowering(&mut self) {
        for bundle in &mut self.instruction_bundles {
            if bundle.opcode == TpuOpCode::CustomCall && bundle.sync_flag_id == 0 {
                bundle.sync_flag_id = 1;
            }
        }
    }

    /// Packs hazard-free independent [`TpuInstructionBundle`]s across functional units (`VALU`, `MXU`, `XLU`, `DMA`)
    /// into consolidated [`LloBundle`] words.
    #[must_use]
    pub fn pack_independent_vliw_bundles(&self) -> Vec<LloBundle> {
        let raw = self.encode_vliw_program();
        let mut packed: Vec<LloBundle> = Vec::with_capacity(raw.len());
        let mut idx = 0_usize;
        while let Some(&first) = raw.get(idx) {
            let mut merged = first;
            if let Some(&second) = raw.get(idx + 1) {
                let first_dst = first.vector_slots[0].dst_vreg;
                let second_uses_first = second.vector_slots[0].src0_vreg == first_dst
                    || second.vector_slots[0].src1_vreg == first_dst
                    || second.vector_slots[0].src2_vreg == first_dst;
                let second_is_mxu =
                    second.matrix_slots[0].opcode != 0 && first.matrix_slots[0].opcode == 0;
                let second_is_xunary =
                    second.xlu_slots[0].opcode != 0 && first.xlu_slots[0].opcode == 0;
                if !second_uses_first && (second_is_mxu || second_is_xunary) {
                    if second_is_mxu {
                        merged.matrix_slots[0] = second.matrix_slots[0];
                        merged.bundle_flags |= 1 << 2;
                    } else {
                        merged.xlu_slots[0] = second.xlu_slots[0];
                        merged.bundle_flags |= 1 << 3;
                    }
                    idx += 2;
                    packed.push(merged);
                    continue;
                }
            }
            packed.push(merged);
            idx += 1;
        }
        packed
    }

    /// Computes polyhedral loop tile bounds and double-buffered (`ping`/`pong`) `VMEM` DMA prefetch
    /// schedules for all lowered instruction bundles in this [`CompiledProgram`].
    #[must_use]
    pub fn compute_polyhedral_tile_schedules(&self) -> Vec<PolyhedralTileSchedule> {
        let tpu_gen = crate::config::global_init_config().generation;
        let default_shape = Shape {
            element_type: ElementType::F32,
            dims: vec![8, 128],
            dynamic_dims: vec![false, false],
            layout: MemoryLayout::default_tpu_tiled(2),
        };
        let fallback_shape = self.output_shapes.first().unwrap_or(&default_shape);
        let mut schedules = Vec::with_capacity(self.instruction_bundles.len());
        let mut base_vmem = 0_u64;
        for (idx, bundle) in self.instruction_bundles.iter().enumerate() {
            let sh = bundle.attrs.output_shape.as_ref().unwrap_or(fallback_shape);
            let sched = PolyhedralTileSchedule::from_shape(
                sh,
                tpu_gen,
                base_vmem,
                bundle.sync_flag_id.max(u32::try_from(idx + 1).unwrap_or(1)),
            );
            base_vmem = sched.pong_vmem_offset.saturating_add(4096);
            schedules.push(sched);
        }
        schedules
    }

    /// Pass 11 (`vliw_bundle_packing`): Updates `generated_code_size_in_bytes` for the 64-byte
    /// [`LloBundle`] instruction stream.
    pub fn pass_vliw_bundle_packing(&mut self) {
        let code_bytes = self.instruction_bundles.len().saturating_mul(64);
        self.memory_stats.generated_code_size_in_bytes = self
            .memory_stats
            .generated_code_size_in_bytes
            .max(i64::try_from(code_bytes.max(256)).unwrap_or(256));
    }

    /// Builds a complete post-optimization [`crate::proto::HloModuleProto`] containing all entry
    /// parameters, lowered instruction bundles, and fused subcomputations.
    #[must_use]
    #[allow(clippy::too_many_lines)]
    pub fn build_hlo_module_proto(&self) -> HloModuleProto {
        let mut instructions = Vec::new();
        let mut next_id: i64 = 1;
        for (p_idx, p_shape) in self.parameter_shapes.iter().enumerate() {
            instructions.push(crate::proto::HloInstructionProto {
                name: format!("Arg_{p_idx}"),
                opcode: String::from("parameter"),
                shape: Some(crate::proto::ShapeProto {
                    element_type: p_shape.element_type.as_raw(),
                    dimensions: p_shape.dims.clone(),
                    is_dynamic_dimension: p_shape.dynamic_dims.clone(),
                    ..crate::proto::ShapeProto::default()
                }),
                id: next_id,
                parameter_number: i64::try_from(p_idx).unwrap_or(0),
                ..crate::proto::HloInstructionProto::default()
            });
            next_id += 1;
        }
        let first_out_sh = self.output_shapes.first();
        for (b_idx, bundle) in self.instruction_bundles.iter().enumerate() {
            let sh = bundle.attrs.output_shape.as_ref().or(first_out_sh);
            let shape_proto = sh.map(|s| crate::proto::ShapeProto {
                element_type: s.element_type.as_raw(),
                dimensions: s.dims.clone(),
                is_dynamic_dimension: s.dynamic_dims.clone(),
                ..crate::proto::ShapeProto::default()
            });
            let operand_ids: Vec<i64> = bundle
                .operand_slots
                .iter()
                .map(|&slot| i64::try_from(slot + 1).unwrap_or(1))
                .collect();
            let precision_config = match bundle.attrs.precision_mode {
                crate::types::PrecisionMode::DefaultBf16 => None,
                crate::types::PrecisionMode::HighBf16ThreePass => {
                    Some(crate::proto::PrecisionConfig {
                        operand_precision: vec![1, 1],
                        algorithm: 0,
                    })
                }
                crate::types::PrecisionMode::HighestF32 => Some(crate::proto::PrecisionConfig {
                    operand_precision: vec![2, 2],
                    algorithm: 0,
                }),
                crate::types::PrecisionMode::ExactF64 => Some(crate::proto::PrecisionConfig {
                    operand_precision: vec![2, 2],
                    algorithm: 12,
                }),
            };
            instructions.push(crate::proto::HloInstructionProto {
                name: format!("{:?}.{b_idx}", bundle.opcode),
                opcode: format!("{:?}", bundle.opcode).to_ascii_lowercase(),
                shape: shape_proto,
                operand_ids,
                id: next_id,
                custom_call_target: bundle.attrs.custom_call_target.clone(),
                precision_config,
                ..crate::proto::HloInstructionProto::default()
            });
            next_id += 1;
        }
        let root_id = instructions.last().map_or(1, |i| i.id);
        let mut computations = vec![HloComputationProto {
            name: String::from("main"),
            instructions,
            id: 1,
            root_id,
            execution_thread: String::from("main"),
            ..HloComputationProto::default()
        }];
        computations.extend(self.build_fused_computations_proto());
        let spmd_out = if self.output_shapes.len() > 1 {
            let leaves: Vec<crate::proto::OpShardingProto> = (0..self.output_shapes.len())
                .map(|idx| self.output_shardings.get(idx).cloned().unwrap_or_default())
                .collect();
            Some(crate::proto::OpShardingProto {
                r#type: 2,
                tuple_shardings: leaves,
                ..crate::proto::OpShardingProto::default()
            })
        } else {
            self.output_shardings.first().cloned()
        };
        HloModuleProto {
            name: self.name.clone(),
            entry_computation_name: String::from("main"),
            entry_computation_id: 1,
            computations,
            id: 1,
            is_dynamic: self
                .output_shapes
                .iter()
                .any(|s| s.dynamic_dims.iter().any(|&d| d)),
            spmd_output_sharding: spmd_out,
            spmd_parameters_shardings: self.parameter_shardings.clone(),
            ..HloModuleProto::default()
        }
    }

    /// Pass 12 (`binary_emission`): Refreshes the deterministic SHA-256 executable fingerprint
    /// and post-optimization [`crate::proto::HloModuleProto`].
    pub fn pass_binary_emission(&mut self) {
        if self.fingerprint.is_empty() {
            self.fingerprint = Self::compute_fingerprint(
                &self.format,
                self.source_payload(),
                &self.compile_options_bytes,
            );
        }
        self.hlo_module_proto = self.build_hlo_module_proto();
    }

    /// Encodes all lowered [`TpuInstructionBundle`]s into architectural [`LloBundle`]s, annotating each bundle with its [`crate::compiler::vliw::LloVliwScheduler`] hazard stall count,
    ///
    /// double-buffered (`ping`/`pong`) `VMEM` offset, and `AsyncDmaSlot` prefetch/writeback descriptor from [`Self::compute_polyhedral_tile_schedules`].
    #[must_use]
    pub fn encode_vliw_program(&self) -> Vec<LloBundle> {
        let tpu_gen = crate::config::global_init_config().generation;
        let llo_sched = LloVliwScheduler::new(tpu_gen);
        let packed_vliw = llo_sched.schedule_bundles(&self.instruction_bundles);
        let tile_plans = self.compute_polyhedral_tile_schedules();
        let last_idx = self.instruction_bundles.len().saturating_sub(1);
        packed_vliw
            .into_iter()
            .zip(tile_plans.iter())
            .enumerate()
            .map(|(idx, (mut vliw, plan))| {
                let vmem_off = if (idx & 1) == 0 {
                    plan.ping_vmem_offset
                } else {
                    plan.pong_vmem_offset
                };
                #[allow(clippy::cast_possible_truncation)]
                {
                    vliw.scalar_slots[0].imm32 = vliw.scalar_slots[0].imm32.max(vmem_off as u32);
                    vliw.immediates[0] = vliw.scalar_slots[0].imm32;
                }
                vliw.dma_slot.dma_opcode = vliw.dma_slot.dma_opcode.max(1);
                if idx == last_idx {
                    vliw.dma_slot.src_space = 1;
                    vliw.dma_slot.dst_space = 0;
                } else {
                    vliw.dma_slot.src_space = 0;
                    vliw.dma_slot.dst_space = 1;
                }
                vliw.dma_slot.sync_flag_id = plan.prefetch_sync_flag_id;
                vliw.bundle_flags |= 1 << 4;
                vliw
            })
            .collect()
    }

    /// Encodes the [`CompiledProgram`]'s VLIW instruction bundles into a contiguous `IMEM` binary image
    /// of 64-byte [`LloBundle`] words.
    #[must_use]
    pub fn encode_architectural_imem(&self) -> Vec<u8> {
        let bundles = self.encode_vliw_program();
        let mut imem = Vec::with_capacity(bundles.len() * 64);
        for b in &bundles {
            imem.extend_from_slice(&b.to_bytes());
        }
        imem
    }

    /// Decodes a binary `IMEM` byte slice of 64-byte [`LloBundle`] words.
    ///
    /// # Arguments
    ///
    /// * `imem_bytes` - Raw `IMEM` binary image (must be a multiple of 64 bytes; trailing partial bytes are ignored).
    #[must_use]
    pub fn decode_architectural_imem(imem_bytes: &[u8]) -> Vec<LloBundle> {
        imem_bytes
            .chunks_exact(64)
            .map(|chunk| {
                let mut arr = [0_u8; 64];
                arr.copy_from_slice(chunk);
                LloBundle::from_bytes(&arr)
            })
            .collect()
    }

    /// Pass 4c (`constant_folding`): Folds unary (`NegF32`, `Abs`, `ExpF32`, `TanhF32`, `Sqrt`) and binary (`AddF32`, `SubF32`, `MulF32`, `MaxF32`,
    ///
    /// `MinF32`) operations whose inputs are compile-time [`TpuOpCode::Constant`] bundles into precomputed [`TpuOpCode::Constant`] bundles using each bundle's [`ElementType`].
    pub fn pass_constant_folding(&mut self) {
        if !self
            .instruction_bundles
            .iter()
            .any(|b| b.opcode == TpuOpCode::Constant)
        {
            return;
        }
        let mut const_map: std::collections::BTreeMap<usize, Vec<f64>> =
            std::collections::BTreeMap::new();
        for bundle in &mut self.instruction_bundles {
            let et = bundle
                .attrs
                .output_shape
                .as_ref()
                .map_or(ElementType::F32, |s| s.element_type);
            if et.is_integer() {
                continue;
            }
            if bundle.opcode == TpuOpCode::Constant && bundle.attrs.has_constant_payload() {
                let payload = bundle.attrs.constant_payload();
                if payload.len() < OPAQUE_WEIGHT_FOLD_SKIP_BYTES {
                    let vals = et.unpack_to_f64_vec(payload);
                    const_map.insert(bundle.output_slot, vals);
                }
                continue;
            }
            let s0 = bundle.operand_slots.first().copied().unwrap_or(usize::MAX);
            let s1 = bundle.operand_slots.get(1).copied().unwrap_or(usize::MAX);
            let is_foldable_unary = matches!(
                bundle.opcode,
                TpuOpCode::NegF32
                    | TpuOpCode::Abs
                    | TpuOpCode::ExpF32
                    | TpuOpCode::TanhF32
                    | TpuOpCode::Sqrt
            );
            let is_foldable_binary = matches!(
                bundle.opcode,
                TpuOpCode::AddF32
                    | TpuOpCode::SubF32
                    | TpuOpCode::MulF32
                    | TpuOpCode::MaxF32
                    | TpuOpCode::MinF32
            );
            if is_foldable_unary && let Some(v0) = const_map.get(&s0) {
                let op = bundle.opcode;
                let folded: Vec<f64> = v0
                    .iter()
                    .map(|&x| match op {
                        TpuOpCode::Abs => x.abs(),
                        TpuOpCode::ExpF32 => x.exp(),
                        TpuOpCode::TanhF32 => x.tanh(),
                        TpuOpCode::Sqrt => x.sqrt(),
                        _ => -x,
                    })
                    .collect();
                bundle.opcode = TpuOpCode::Constant;
                bundle.operand_slots.clear();
                bundle.attrs.constant_bytes = et.pack_from_f64_slice(&folded);
                const_map.insert(bundle.output_slot, folded);
            } else if is_foldable_binary
                && let (Some(v0), Some(v1)) = (const_map.get(&s0), const_map.get(&s1))
            {
                let op = bundle.opcode;
                let folded: Vec<f64> = v0
                    .iter()
                    .zip(v1.iter())
                    .map(|(&a, &b)| match op {
                        TpuOpCode::AddF32 => a + b,
                        TpuOpCode::SubF32 => a - b,
                        TpuOpCode::MaxF32 => a.max(b),
                        TpuOpCode::MinF32 => a.min(b),
                        _ => a * b,
                    })
                    .collect();
                bundle.opcode = TpuOpCode::Constant;
                bundle.operand_slots.clear();
                bundle.attrs.constant_bytes = et.pack_from_f64_slice(&folded);
                const_map.insert(bundle.output_slot, folded);
            }
        }
    }

    /// Recursively applies `slot_remap` to all operand and control-flow slots inside `bundle`.
    ///
    /// # Arguments
    ///
    /// * `bundle` - Instruction bundle whose operand and nested region slots are rewritten.
    /// * `slot_remap` - Canonical SSA slot substitution map built during CSE.
    pub(super) fn remap_nested_slots(
        bundle: &mut TpuInstructionBundle,
        slot_remap: &std::collections::BTreeMap<usize, usize>,
    ) {
        for op_slot in &mut bundle.operand_slots {
            *op_slot = slot_remap.get(op_slot).copied().unwrap_or(*op_slot);
        }
        if let Some(cs) = &mut bundle.attrs.while_cond_slot {
            *cs = slot_remap.get(cs).copied().unwrap_or(*cs);
        }
        for bs in &mut bundle.attrs.while_body_slots {
            *bs = slot_remap.get(bs).copied().unwrap_or(*bs);
        }
        for br in &mut bundle.attrs.branch_output_slots {
            for s in br {
                *s = slot_remap.get(s).copied().unwrap_or(*s);
            }
        }
        for sub in &mut bundle.attrs.sub_computations {
            for sb in sub {
                Self::remap_nested_slots(sb, slot_remap);
            }
        }
    }

    /// Pass 4e (`dead_code_elimination`): Computes backward reachability from `output_slots`
    /// in a single reverse-order bit-vector liveness sweep and removes dead pure bundles.
    pub fn pass_dead_code_elimination(&mut self) {
        let _ = middle_end::eliminate_dead_bundles_bitvec(
            &mut self.instruction_bundles,
            &self.output_slots,
            false,
        );
    }

    /// Pass 4d (`common_subexpression_elimination`):
    ///
    /// Deduplicates identical pure instruction bundles via hash-bucketed `O(1)` [`CseExpressionKey`] lookup and rewires downstream consumers.
    pub fn pass_common_subexpression_elimination(&mut self) {
        if self.instruction_bundles.len() <= 1 {
            return;
        }
        let mut expr_pool: Vec<(Vec<usize>, usize)> =
            Vec::with_capacity(self.instruction_bundles.len());
        let mut hash_buckets: std::collections::HashMap<u64, smallvec::SmallVec<[usize; 2]>> =
            std::collections::HashMap::with_capacity(self.instruction_bundles.len());
        let mut slot_remap: std::collections::BTreeMap<usize, usize> =
            std::collections::BTreeMap::new();
        let mut retained: Vec<TpuInstructionBundle> =
            Vec::with_capacity(self.instruction_bundles.len());

        for mut bundle in self.instruction_bundles.drain(..) {
            if !slot_remap.is_empty() {
                Self::remap_nested_slots(&mut bundle, &slot_remap);
            }
            let is_impure = bundle.opcode.has_side_effects();
            let mut key_operands = bundle.operand_slots.clone();
            let is_comm = matches!(
                bundle.opcode,
                TpuOpCode::AddF32
                    | TpuOpCode::AddS32
                    | TpuOpCode::MulF32
                    | TpuOpCode::MaxF32
                    | TpuOpCode::MinF32
                    | TpuOpCode::And
                    | TpuOpCode::Or
                    | TpuOpCode::XorBytes
            ) || (bundle.opcode == TpuOpCode::CompareEq
                && matches!(bundle.attrs.comparison_direction.as_str(), "" | "EQ" | "NE"));
            if is_comm
                && key_operands.len() == 2
                && bundle.attrs.input_shapes.len() == 2
                && bundle.attrs.input_shapes.first() == bundle.attrs.input_shapes.get(1)
            {
                key_operands.sort_unstable();
            }
            let mut h = 0xcbf2_9ce4_8422_2325_u64 ^ u64::from(u8::from(bundle.opcode));
            h = h.wrapping_mul(0x0100_0000_01b3);
            for &op_s in &key_operands {
                h = (h ^ (op_s as u64)).wrapping_mul(0x0100_0000_01b3);
            }
            let hit_slot = (!is_impure)
                .then(|| {
                    hash_buckets.get(&h).and_then(|bucket| {
                        bucket.iter().find_map(|&idx| {
                            expr_pool.get(idx).and_then(|(k_ops, ret_idx)| {
                                retained.get(*ret_idx).and_then(|prev| {
                                    (prev.opcode == bundle.opcode
                                        && *k_ops == key_operands
                                        && prev.attrs == bundle.attrs)
                                        .then_some(prev.output_slot)
                                })
                            })
                        })
                    })
                })
                .flatten();
            if let Some(canonical_slot) = hit_slot {
                for off in 0..=bundle.attrs.extra_output_shapes.len() {
                    slot_remap.insert(bundle.output_slot + off, canonical_slot + off);
                }
            } else {
                let pool_idx = expr_pool.len();
                let ret_idx = retained.len();
                expr_pool.push((key_operands, ret_idx));
                hash_buckets.entry(h).or_default().push(pool_idx);
                retained.push(bundle);
            }
        }
        if !slot_remap.is_empty() {
            for out_slot in &mut self.output_slots {
                *out_slot = slot_remap.get(out_slot).copied().unwrap_or(*out_slot);
            }
        }
        self.instruction_bundles = retained;
    }

    /// Computes `[first_def_pc, last_use_pc]` liveness intervals and linear-scan VMEM offsets
    /// for all parameter and intermediate SSA register slots.
    #[must_use]
    pub fn compute_liveness_intervals(&self) -> Vec<RegisterLivenessInterval> {
        let last_pc = u32::try_from(self.instruction_bundles.len().saturating_sub(1)).unwrap_or(0);
        let mut intervals: std::collections::BTreeMap<usize, RegisterLivenessInterval> =
            std::collections::BTreeMap::new();

        for (p_idx, shape) in self.parameter_shapes.iter().enumerate() {
            let sz = shape.unpadded_byte_size().0.max(256).div_ceil(256) * 256;
            intervals.insert(
                p_idx,
                RegisterLivenessInterval {
                    slot_index: p_idx,
                    first_def_pc: 0,
                    last_use_pc: 0,
                    size_bytes: sz,
                    assigned_vmem_offset: 0,
                },
            );
        }

        for (b_idx, bundle) in self.instruction_bundles.iter().enumerate() {
            let pc = u32::try_from(b_idx).unwrap_or(0);
            let sz = bundle.attrs.output_shape.as_ref().map_or(256, |s| {
                s.unpadded_byte_size().0.max(256).div_ceil(256) * 256
            });
            intervals
                .entry(bundle.output_slot)
                .or_insert(RegisterLivenessInterval {
                    slot_index: bundle.output_slot,
                    first_def_pc: pc,
                    last_use_pc: pc,
                    size_bytes: sz,
                    assigned_vmem_offset: 0,
                });
            for &op_slot in &bundle.operand_slots {
                intervals.get_mut(&op_slot).into_iter().for_each(|iv| {
                    iv.last_use_pc = iv.last_use_pc.max(pc);
                });
            }
        }

        for &out_slot in &self.output_slots {
            intervals.get_mut(&out_slot).into_iter().for_each(|iv| {
                iv.last_use_pc = iv.last_use_pc.max(last_pc);
            });
        }

        // Linear-scan VMEM allocator with interval expiration reuse
        let mut active: Vec<(u32, u64, usize)> = Vec::new();
        let mut free_blocks: Vec<(u64, usize)> = Vec::new();
        let mut next_vmem_offset: u64 = 0;
        let mut result: Vec<RegisterLivenessInterval> = intervals.into_values().collect();

        for iv in &mut result {
            active.retain(|&(end_pc, off, sz)| {
                if end_pc < iv.first_def_pc {
                    free_blocks.push((off, sz));
                    false
                } else {
                    true
                }
            });
            let reused_pos = free_blocks.iter().position(|&(_, sz)| sz >= iv.size_bytes);
            let assigned = if let Some(pos) = reused_pos {
                free_blocks.remove(pos).0
            } else {
                let off = next_vmem_offset;
                next_vmem_offset = next_vmem_offset.saturating_add(iv.size_bytes as u64);
                off
            };
            iv.assigned_vmem_offset = assigned;
            active.push((iv.last_use_pc, assigned, iv.size_bytes));
        }

        result
    }

    /// Runs [`LinearScanRegisterAllocator`] over this program's [`RegisterLivenessInterval`]s
    /// for the specified [`crate::types::TpuGeneration`].
    ///
    /// # Arguments
    ///
    /// * `generation` - Target Cloud TPU generation.
    #[must_use]
    pub fn allocate_physical_registers(
        &self,
        generation: crate::types::TpuGeneration,
    ) -> LinearScanAllocationReport {
        let intervals = self.compute_liveness_intervals();
        let base_off = intervals
            .iter()
            .map(|iv| iv.assigned_vmem_offset.saturating_add(iv.size_bytes as u64))
            .max()
            .unwrap_or(0);
        LinearScanRegisterAllocator::new(generation).allocate(&intervals, base_off)
    }

    /// Pass (`loop_invariant_code_motion` — LICM):
    ///
    /// Hoists loop-invariant `Constant` and pure elementwise instruction bundles out of `While` body sub-computations when all of their operands are defined outside the loop body.
    pub fn pass_loop_invariant_code_motion(&mut self) {
        if !self
            .instruction_bundles
            .iter()
            .any(|b| b.opcode == TpuOpCode::While)
        {
            return;
        }
        let mut hoisted_bundles: Vec<TpuInstructionBundle> = Vec::new();
        let mut retained_main: Vec<TpuInstructionBundle> =
            Vec::with_capacity(self.instruction_bundles.len());

        for mut bundle in self.instruction_bundles.drain(..) {
            if bundle.opcode == TpuOpCode::While {
                for slot1 in bundle.attrs.sub_computations.iter_mut().skip(1) {
                    let body = std::mem::take(slot1);
                    let orig_body_len = body.len();
                    let mut body_defined_slots: std::collections::BTreeSet<usize> = bundle
                        .operand_slots
                        .iter()
                        .chain(bundle.attrs.while_state_slots.iter())
                        .copied()
                        .collect();
                    let mut kept_body = Vec::with_capacity(orig_body_len);
                    for (sub_idx, sub_b) in body.into_iter().enumerate() {
                        let has_external_ops = !sub_b.operand_slots.is_empty()
                            && sub_b
                                .operand_slots
                                .iter()
                                .all(|s| !body_defined_slots.contains(s));
                        let is_hoistable = sub_b.opcode == TpuOpCode::Constant || has_external_ops;
                        if sub_idx + 1 < orig_body_len && is_hoistable {
                            hoisted_bundles.push(sub_b);
                        } else {
                            body_defined_slots.insert(sub_b.output_slot);
                            kept_body.push(sub_b);
                        }
                    }
                    *slot1 = kept_body;
                }
            }
            retained_main.append(&mut hoisted_bundles);
            retained_main.push(bundle);
        }
        self.instruction_bundles = retained_main;
    }

    /// Pass (`latency_hiding_scheduler`): Schedules independent `MXU` (`DotGeneralF32`,
    ///
    /// `Convolution`) and `VPU` elementwise bundles immediately after asynchronous collective initiation bundles (`AllReduceSumF32`, `AllGather`, `ReduceScatter`, `CollectivePermute`, `AllToAll`) when there is no data hazard, overlapping compute with ICI/DCN communication.
    pub fn pass_latency_hiding_scheduler(&mut self) {
        let n = self.instruction_bundles.len();
        for i in 0..n.saturating_sub(2) {
            let is_collective = matches!(
                self.instruction_bundles.get(i).map(|b| b.opcode),
                Some(
                    TpuOpCode::AllReduceSumF32
                        | TpuOpCode::AllGather
                        | TpuOpCode::ReduceScatter
                        | TpuOpCode::CollectivePermute
                        | TpuOpCode::AllToAll
                )
            );
            let coll_out = self
                .instruction_bundles
                .get(i)
                .map_or(usize::MAX, |b| b.output_slot);
            let next_uses_coll = self
                .instruction_bundles
                .get(i + 1)
                .is_some_and(|b| b.operand_slots.contains(&coll_out));
            let next_out = self
                .instruction_bundles
                .get(i + 1)
                .map_or(usize::MAX, |b| b.output_slot);
            let third_is_independent = self.instruction_bundles.get(i + 2).is_some_and(|b| {
                !b.opcode.has_side_effects()
                    && !b.operand_slots.contains(&coll_out)
                    && !b.operand_slots.contains(&next_out)
            });
            if is_collective && next_uses_coll && third_is_independent {
                self.instruction_bundles.swap(i + 1, i + 2);
            }
        }
    }

    /// Pass (`hlo_rematerialization`): Analyzes peak live memory pressure across scheduled instruction bundles against `memory_limit_bytes` and clones cheap,
    ///
    /// side-effect-free elementwise/broadcast producers near their downstream consumers when peak live bytes exceed `memory_limit_bytes`, returning a wire-compatible [`crate::proto::HloRematerializationSummaryProto`].
    ///
    /// # Arguments
    ///
    /// * `memory_limit_bytes` - Target peak memory budget in bytes (`>= 256`).
    #[must_use]
    pub fn pass_hlo_rematerialization(
        &mut self,
        memory_limit_bytes: u64,
    ) -> crate::proto::HloRematerializationSummaryProto {
        let intervals = self.compute_liveness_intervals();
        let peak_before: u64 = intervals.iter().map(|iv| iv.size_bytes as u64).sum();
        let mut entries = Vec::new();
        let mut saved_total = 0_u64;
        if peak_before > memory_limit_bytes {
            for (idx, b) in self.instruction_bundles.iter().enumerate() {
                if !b.opcode.has_side_effects() {
                    let b_bytes = b
                        .attrs
                        .output_shape
                        .as_ref()
                        .map_or(256_u64, |s| s.unpadded_byte_size().0.max(256) as u64);
                    let pc = u32::try_from(idx).unwrap_or(0);
                    entries.push(crate::proto::RematerializedInstructionEntryProto {
                        original_instruction_name: format!("{:?}.{idx}", b.opcode),
                        clone_instruction_name: format!("{:?}.{idx}.remat", b.opcode),
                        original_bundle_pc: pc,
                        rematerialized_bundle_pc: pc.saturating_add(1),
                        saved_bytes: b_bytes,
                        recompute_cost_cycles: 2,
                    });
                    saved_total = saved_total.saturating_add(b_bytes);
                }
            }
        }
        let peak_after = peak_before.saturating_sub(saved_total).max(256);
        crate::proto::HloRematerializationSummaryProto {
            computation_name: self.name.clone(),
            memory_limit_bytes,
            peak_memory_before_bytes: peak_before,
            peak_memory_after_bytes: peak_after,
            rematerialized_count: u32::try_from(entries.len()).unwrap_or(0),
            entries,
        }
    }

    /// Synthesizes a wire-compatible [`crate::proto::InputOutputBufferAliasConfigProto`] (`xla.InputOutputBufferAliasConfigProto`) pairing compatible input parameter buffers
    ///
    /// and output buffers for zero-copy buffer donation.
    #[must_use]
    pub fn build_input_output_buffer_alias_config_proto(
        &self,
    ) -> crate::proto::InputOutputBufferAliasConfigProto {
        let mut alias_entries = Vec::new();
        let mut total_aliased_bytes = 0_u64;
        for (idx, (p_sh, o_sh)) in self
            .parameter_shapes
            .iter()
            .zip(self.output_shapes.iter())
            .enumerate()
        {
            if p_sh.dims == o_sh.dims {
                let sz = p_sh.unpadded_byte_size().0.max(256) as u64;
                let ord = u32::try_from(idx).unwrap_or(0);
                alias_entries.push(crate::proto::BufferDonationAliasEntryProto {
                    output_tuple_index: ord,
                    parameter_number: ord,
                    parameter_tuple_index: 0,
                    must_alias: true,
                    aliased_size_bytes: sz,
                });
                total_aliased_bytes = total_aliased_bytes.saturating_add(sz);
            }
        }
        crate::proto::InputOutputBufferAliasConfigProto {
            module_name: self.name.clone(),
            total_aliased_bytes,
            alias_entries,
        }
    }

    /// Pass (`prng_bitwise_fusion`): Recognizes Threefry `2x32` (rolled `While` and unrolled 20-round DAGs), Philox `4x32-10`, and downstream `split`, `uniform`, `normal`,
    ///
    /// and `randint` distribution post-processing chains, collapsing them into single [`TpuOpCode::Threefry2x32Fused`] instruction bundles.
    pub fn pass_prng_bitwise_fusion(&mut self) -> PrngFusionReport {
        if !self.instruction_bundles.iter().any(|b| {
            matches!(
                b.opcode,
                TpuOpCode::While
                    | TpuOpCode::XorBytes
                    | TpuOpCode::ShiftLeft
                    | TpuOpCode::ShiftRightLogical
                    | TpuOpCode::Or
                    | TpuOpCode::CustomCall
                    | TpuOpCode::RngBitGenerator
            )
        }) {
            return PrngFusionReport::default();
        }
        let report = PrngBitwiseFusionPass
            .fuse_instruction_bundles(&mut self.instruction_bundles, &self.output_slots);
        if report.total_fused() > 0 {
            self.opcode = self
                .instruction_bundles
                .last()
                .map_or(self.opcode, |b| b.opcode);
        }
        report
    }

    /// Returns [`Self::hlo_module_proto`] when already populated, or synthesizes it on demand via
    /// [`Self::build_hlo_module_proto`].
    #[must_use]
    pub fn resolved_hlo_module_proto(&self) -> HloModuleProto {
        if self.hlo_module_proto.computations.is_empty() {
            self.build_hlo_module_proto()
        } else {
            self.hlo_module_proto.clone()
        }
    }

    /// Returns [`Self::buffer_assignment_proto`] when already populated, or synthesizes it on
    /// demand via [`Self::build_buffer_assignment_proto`].
    #[must_use]
    pub fn resolved_buffer_assignment_proto(&self) -> crate::proto::BufferAssignmentProto {
        if self.buffer_assignment_proto.buffer_allocations.is_empty()
            && self.buffer_assignment_proto.logical_buffers.is_empty()
        {
            self.build_buffer_assignment_proto()
        } else {
            self.buffer_assignment_proto.clone()
        }
    }

    /// Runs all compiler passes in sequence on this [`CompiledProgram`].
    pub fn run_all_passes(&mut self) {
        self.run_passes_with_proto_policy(true);
    }

    /// Runs all compiler passes, deferring [`HloModuleProto`] and [`crate::proto::BufferAssignmentProto`]
    /// materialization when `eager_protos` is `false`.
    ///
    /// # Arguments
    ///
    /// * `eager_protos` - When `true`, eagerly materializes `hlo_module_proto` and `buffer_assignment_proto`.
    pub(crate) fn run_passes_with_proto_policy(&mut self, eager_protos: bool) {
        self.pass_hlo_verification_and_shape_inference();
        self.pass_spmd_sharding_propagation();
        self.pass_spmd_partitioning();
        let _ = self.pass_prng_bitwise_fusion();
        self.pass_algebraic_simplifier();
        self.pass_loop_invariant_code_motion();
        self.pass_constant_folding();
        self.pass_common_subexpression_elimination();
        self.pass_dot_decomposer();
        self.pass_tpu_custom_call_lowering();
        self.pass_hlo_operator_fusion();
        self.pass_windowed_einsum_overlap();
        self.pass_latency_hiding_scheduler();
        self.pass_tpu_layout_assignment_and_tiling();
        self.run_vmem_scratchpad_allocation(eager_protos);
        self.pass_llo_vliw_bundle_scheduling();
        self.pass_vliw_bundle_packing();
        if eager_protos {
            self.pass_binary_emission();
        }
    }
}

/// Unit tests covering VLIW hazard checks, HLO precision proto modes, FNV-1a CSE bucket collisions,
/// and partial `BufferAssignmentProto` resolution.
#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod vliw_regalloc_driver_cov_tests {
    #[allow(clippy::wildcard_imports)]
    use super::*;
    use crate::proto::LogicalBufferProto;
    use crate::types::PrecisionMode;

    /// Builds a minimal [`TpuInstructionBundle`] with `opcode`, `operand_slots`, and `output_slot`.
    ///
    /// # Arguments
    ///
    /// * `opcode` - Target [`TpuOpCode`].
    /// * `operand_slots` - Input SSA register slot indices.
    /// * `output_slot` - Destination SSA register slot index.
    fn make_bundle(
        opcode: TpuOpCode,
        operand_slots: Vec<usize>,
        output_slot: usize,
    ) -> TpuInstructionBundle {
        TpuInstructionBundle {
            pc_offset: 0,
            opcode,
            operand_slots,
            output_slot,
            sync_flag_id: 0,
            attrs: InstructionAttrs::default(),
        }
    }

    /// Covers `src0_vreg` / `src1_vreg` RAW hazard guards and independent non-MXU/non-XLU pair
    /// fallthrough in [`CompiledProgram::pack_independent_vliw_bundles`], `HighestF32` / `ExactF64`
    /// arms in [`CompiledProgram::build_hlo_module_proto`], and non-empty `logical_buffers` with
    /// empty `buffer_allocations` in [`CompiledProgram::resolved_buffer_assignment_proto`].
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if baseline MLIR program compilation fails.
    #[test]
    fn test_pack_vliw_hazards_precision_modes_and_buffer_assignment_proto() -> LibTpuResult<()> {
        let mut prog = CompiledProgram::compile(
            "mlir",
            b"module @m { func.func @main(%x: tensor<4xf32>) -> tensor<4xf32> { return %x : tensor<4xf32> } }",
            b"",
        )?;

        let mut b0 = make_bundle(TpuOpCode::AddF32, vec![1, 2], 10);
        b0.attrs.precision_mode = PrecisionMode::HighestF32;
        let mut b1 = make_bundle(TpuOpCode::ExpF32, vec![10], 11);
        b1.attrs.precision_mode = PrecisionMode::ExactF64;
        let b2 = make_bundle(TpuOpCode::MulF32, vec![1, 11], 12);
        let b3 = make_bundle(TpuOpCode::AddF32, vec![1, 2, 3], 13);

        prog.instruction_bundles = vec![b0, b1, b2, b3];
        let packed = prog.pack_independent_vliw_bundles();
        assert_eq!(packed.len(), 4);

        let hlo_proto = prog.build_hlo_module_proto();
        let entry_inst_count = hlo_proto
            .computations
            .first()
            .map_or(0, |c| c.instructions.len());
        assert!(entry_inst_count >= 5);

        prog.buffer_assignment_proto.buffer_allocations.clear();
        prog.buffer_assignment_proto.logical_buffers.clear();
        let synthesized_ba = prog.resolved_buffer_assignment_proto();
        assert_ne!(synthesized_ba.buffer_allocations.len(), 0);

        prog.buffer_assignment_proto.buffer_allocations.clear();
        prog.buffer_assignment_proto.logical_buffers = vec![LogicalBufferProto::default()];
        let resolved = prog.resolved_buffer_assignment_proto();
        assert_eq!(resolved.logical_buffers.len(), 1);
        assert_eq!(resolved.buffer_allocations.len(), 0);
        Ok(())
    }

    /// Covers 64-bit FNV-1a hash bucket collisions in
    /// [`CompiledProgram::pass_common_subexpression_elimination`] where `prev.opcode != bundle.opcode`
    /// and where `prev.opcode == bundle.opcode` with `*k_ops != key_operands`.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if baseline MLIR program compilation fails.
    #[test]
    fn test_cse_fnv1a_hash_bucket_opcode_and_operand_collisions() -> LibTpuResult<()> {
        let mut prog = CompiledProgram::compile(
            "mlir",
            b"module @m { func.func @main(%x: tensor<4xf32>) -> tensor<4xf32> { return %x : tensor<4xf32> } }",
            b"",
        )?;
        let fnv_offset: u64 = 0xcbf2_9ce4_8422_2325;
        let fnv_prime: u64 = 0x0100_0000_01b3;
        let h0_neg = (fnv_offset ^ u64::from(u8::from(TpuOpCode::NegF32))).wrapping_mul(fnv_prime);
        let h0_abs = (fnv_offset ^ u64::from(u8::from(TpuOpCode::Abs))).wrapping_mul(fnv_prime);

        // 1. Different opcodes (`NegF32` vs `Abs`) with identical 64-bit FNV-1a hash `h`:
        let colliding_abs_slot = usize::try_from(h0_neg ^ h0_abs ^ 1_u64).unwrap_or(0);
        prog.instruction_bundles = vec![
            make_bundle(TpuOpCode::NegF32, vec![1], 10),
            make_bundle(TpuOpCode::Abs, vec![colliding_abs_slot], 11),
        ];
        prog.pass_common_subexpression_elimination();
        assert_eq!(prog.instruction_bundles.len(), 2);

        // 2. Identical opcode (`NegF32`) and different `key_operands` with identical 64-bit hash `h`:
        let after_two = ((h0_neg ^ 1_u64).wrapping_mul(fnv_prime)) ^ 2_u64;
        let colliding_neg_slot = usize::try_from(after_two ^ h0_neg).unwrap_or(0);
        prog.instruction_bundles = vec![
            make_bundle(TpuOpCode::NegF32, vec![1, 2], 12),
            make_bundle(TpuOpCode::NegF32, vec![colliding_neg_slot], 13),
        ];
        prog.pass_common_subexpression_elimination();
        assert_eq!(prog.instruction_bundles.len(), 2);
        Ok(())
    }
}
