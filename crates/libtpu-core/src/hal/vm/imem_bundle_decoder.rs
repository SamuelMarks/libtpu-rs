//! `IMEM` binary bitstream execution, `DeepSea` proto runner, and `CoreDump` synthesis.

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;
use crate::compiler::TpuInstructionBundleVliwExt as _;

impl TpuCoreVmState {
    /// Executes a binary `IMEM` stream of 64-byte [`crate::compiler::LloBundle`] words directly via a PC-driven instruction fetch loop (`self.pc`),
    ///
    /// performing real `D0` DMA transfers between `hbm` and `self.vmem_allocations`, `S0` scalar ALU and conditional PC branching, `V0` vector tile arithmetic, `X0` transcendental/permute operations, and `M0` systolic array contractions.
    ///
    /// # Arguments
    ///
    /// * `imem_bytes` - Raw `IMEM` binary image (must be a non-empty multiple of 64 bytes).
    /// * `hbm` - Mutable slice representing on-device HBM memory for `D0` DMA reads and writes.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::DeserializationFailed`] if `imem_bytes` is empty or not a 64-byte multiple.
    pub fn execute_imem_program(
        &mut self,
        imem_bytes: &[u8],
        hbm: &mut [u8],
    ) -> LibTpuResult<VmExecutionReport> {
        if imem_bytes.is_empty() || (imem_bytes.len() & 63) != 0 {
            return Err(LibTpuError::DeserializationFailed {
                reason: format!(
                    "IMEM program size ({}) must be a non-empty multiple of 64 bytes",
                    imem_bytes.len()
                ),
            });
        }
        let bundles = CompiledProgram::decode_architectural_imem(imem_bytes);
        let num_bundles = bundles.len();
        self.pc = 0;
        let mut bundles_retired = 0_u64;
        let mut dma_transfers = 0_u64;
        let mut cur_idx = 0_usize;

        while let Some(bundle) = bundles.get(cur_idx) {
            self.pc = u32::try_from(cur_idx * 64).unwrap_or(0);
            // If D0 DMA is active (dma_opcode == 1: HBM -> VMEM), stage HBM slice into VMEM
            if bundle.dma_slot.dma_opcode == 1 {
                let req_bytes = usize::try_from(bundle.dma_slot.sync_flag_id)
                    .unwrap_or(256)
                    .max(256);
                let tile_len = hbm.len().min(req_bytes);
                let vmem_key = u64::from(bundle.dma_slot.src_space) * 32;
                self.vmem_allocations
                    .insert(vmem_key, hbm.get(..tile_len).unwrap_or(&[]).to_vec());
                dma_transfers += 1;
            }
            self.step_vliw_bundle(bundle);
            // If D0 DMA is VMEM -> HBM writeback (dma_opcode == 2), write result tile to HBM
            if bundle.dma_slot.dma_opcode == 2 {
                #[allow(clippy::cast_possible_truncation)]
                let dst_reg = (bundle.vector_slot().dst_vreg & 255) as u8;
                let default_tile = vec![0_u8; 16];
                let tile = self.vreg_tiles.get(&dst_reg).unwrap_or(&default_tile);
                let copy_len = hbm.len().min(tile.len());
                hbm.get_mut(..copy_len)
                    .unwrap_or(&mut [])
                    .copy_from_slice(tile.get(..copy_len).unwrap_or(&[]));
                dma_transfers += 1;
            }
            bundles_retired += 1;
            let s0 = bundle.scalar_slot();
            if s0.opcode == 5 {
                let target_idx = (s0.imm32 as usize) / 64;
                cur_idx = target_idx.min(num_bundles);
                continue;
            }
            let preg_idx = usize::from(s0.dst_sreg) & 15;
            if s0.opcode == 6 && val_at(&self.preg, preg_idx, false) {
                let target_idx = (s0.imm32 as usize) / 64;
                cur_idx = target_idx.min(num_bundles);
                continue;
            }
            if s0.opcode == 7 {
                // Architectural Halt
                break;
            }
            if s0.opcode == 8 {
                #[allow(clippy::cast_possible_truncation)]
                {
                    self.sreg[31] = ((cur_idx + 1) * 64) as u64;
                }
                let target_idx = (s0.imm32 as usize) / 64;
                cur_idx = target_idx.min(num_bundles);
                continue;
            }
            if s0.opcode == 9 {
                let ret_idx = usize::try_from(self.sreg[31] / 64).unwrap_or(num_bundles);
                cur_idx = ret_idx.min(num_bundles);
                continue;
            }
            cur_idx += 1;
        }

        Ok(VmExecutionReport {
            final_pc: self.pc,
            bundles_retired,
            dma_transfers,
            cycles_executed: self.cycles_executed,
        })
    }

    /// Loads a raw serialized 64-byte VLIW `IMEM` binary stream,
    ///
    /// reconstructs the architectural [`crate::compiler::TpuInstructionBundle`] sequence from the decoded 512-bit instruction words, and executes the program standalone over `input_buffers` to produce `output_count` output buffers.
    ///
    /// # Arguments
    ///
    /// * `imem_bytes` - Raw `IMEM` binary image (must be a non-empty multiple of 64 bytes).
    /// * `input_buffers` - Input HBM tensor byte buffers transferred into VMEM slots `0..inputs.len()`.
    /// * `output_count` - Number of output tensor buffers requested by the caller.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::DeserializationFailed`] if `imem_bytes` is empty, not a multiple of 64 bytes,
    /// or contains an invalid VLIW opcode.
    pub fn execute_imem_binary(
        &mut self,
        imem_bytes: &[u8],
        input_buffers: Vec<Vec<u8>>,
        output_count: usize,
    ) -> LibTpuResult<Vec<Vec<u8>>> {
        if imem_bytes.is_empty() || (imem_bytes.len() & 63) != 0 {
            return Err(LibTpuError::DeserializationFailed {
                reason: format!(
                    "IMEM binary size ({}) must be a non-empty multiple of 64 bytes",
                    imem_bytes.len()
                ),
            });
        }
        let mut ir_bundles = Vec::with_capacity(imem_bytes.len() / 64);
        let mut output_slots = Vec::new();
        for (idx, chunk) in imem_bytes.chunks_exact(64).enumerate() {
            let vb = crate::compiler::decode_canonical_64b_bundle(chunk, idx * 64)?;
            let ib = TpuInstructionBundle::from_llo_bundle(&vb, u32::try_from(idx).unwrap_or(0))?;
            output_slots.push(ib.output_slot);
            ir_bundles.push(ib);
        }
        let last_out = output_slots.last().copied().unwrap_or(0);
        let first_op = ir_bundles
            .first()
            .map_or(crate::compiler::TpuOpCode::Identity, |b| b.opcode);
        let synthetic_prog = CompiledProgram {
            name: String::from("imem_binary_program"),
            format: String::from("imem"),
            program_format: crate::compiler::ProgramFormat::Mlir,
            opcode: first_op,
            instruction_bundles: ir_bundles,
            output_slots: vec![last_out; output_count.max(1)],
            parameter_shapes: Vec::new(),
            output_shapes: Vec::new(),
            parameter_shardings: Vec::new(),
            output_shardings: Vec::new(),
            explicit_parameter_shardings: Vec::new(),
            explicit_output_shardings: Vec::new(),
            global_parameter_shapes: Vec::new(),
            global_output_shapes: Vec::new(),
            parameter_memory_kinds: Vec::new(),
            output_memory_kinds: Vec::new(),
            fingerprint: String::from("imem"),
            num_replicas: 1,
            num_partitions: 1,
            cost_analysis: crate::compiler::CostAnalysis {
                flops: 1.0,
                transcendentals: 0.0,
                bytes_accessed: 256.0,
                optimal_seconds: 1.0e-6,
            },
            memory_stats: crate::compiler::CompiledMemoryStats {
                generated_code_size_in_bytes: i64::try_from(imem_bytes.len()).unwrap_or(256),
                argument_size_in_bytes: 256,
                output_size_in_bytes: 256,
                alias_size_in_bytes: 0,
                temp_size_in_bytes: 256,
            },
            hlo_module_proto: crate::proto::HloModuleProto::default(),
            buffer_assignment_proto: crate::proto::BufferAssignmentProto::default(),
            mosaic_metadata: crate::compiler::MosaicTargetMetadata::default(),
            source_bytes: Vec::new(),
            compile_options_bytes: Vec::new(),
            buffer_donations: Vec::new(),
            source_slab: None,
            sealed_resident_hash64: 0,
        };
        Ok(self.execute_compiled_program(&synthetic_prog, input_buffers, output_count))
    }

    /// Initializes `SyncFlag` counters and executes all `IMEM` overlays in a [`crate::proto::DeepseaExecutableProto`].
    ///
    /// # Arguments
    ///
    /// * `ds_exec` - Compiled [`crate::proto::DeepseaExecutableProto`] payload.
    pub fn execute_deepsea_proto(&mut self, ds_exec: &crate::proto::DeepseaExecutableProto) {
        if let Some(ref core_prog) = ds_exec.core_program {
            for seg_set in &core_prog.memory_segments {
                if !seg_set.initialized_data.is_empty() {
                    self.execute_imem_bytes(&seg_set.initialized_data);
                }
            }
        }
    }

    /// Dispatches a `TN_QUEUE_CONTINUATION` [`crate::proto::HostCommandEnvelopeProto`] event, updating the `SREG[0]` continuation sequence register,
    ///
    /// processing `IMEM` or `DMA_H2D` payloads when `opcode == 1` or `opcode == 2`, and incrementing `SYNC_FLAGS[0]`.
    ///
    /// # Arguments
    ///
    /// * `cmd` - Host command envelope from the `TensorCore` continuation queue.
    pub fn dispatch_host_command(&mut self, cmd: &crate::proto::HostCommandEnvelopeProto) {
        self.sreg[0] = cmd.continuation_id;
        if cmd.opcode == 1 {
            self.execute_imem_bytes(&cmd.payload);
        } else {
            self.vmem_allocations
                .insert(cmd.continuation_id * 256, cmd.payload.clone());
        }
        self.sync_flags[0] = self.sync_flags[0].wrapping_add(1);
    }

    /// Synthesizes a structured [`crate::proto::CoreDumpProto`] (`asic_sw.CoreDump`) snapshot
    /// from the current `TensorCore` architectural register and `PC` state.
    ///
    /// # Arguments
    ///
    /// * `reason` - Diagnostic collection reason string (e.g., `"HBM_WATCHDOG_TIMEOUT"` or `"USER_TRIGGERED"`).
    #[must_use]
    pub fn synthesize_coredump_proto(&self, reason: &str) -> crate::proto::CoreDumpProto {
        crate::proto::CoreDumpProto {
            generic_results: Some(crate::proto::CoredumpResultsProto {
                general: Some(crate::proto::CoredumpGeneralInfoProto {
                    machine_name: Some(String::from("tpu-node-0")),
                    kernel_version: Some(String::from("6.6.0-gasket")),
                    ..crate::proto::CoredumpGeneralInfoProto::default()
                }),
                anomalies: vec![crate::proto::CoredumpInfoProto {
                    category: Some(0),
                    description: Some(format!("Core 0 at PC={:#x} ({reason})", self.pc)),
                    tag: vec![String::from("ACTIVE"), String::from(reason)],
                    print: Some(true),
                }],
                ..crate::proto::CoredumpResultsProto::default()
            }),
            chip_specific: None,
        }
    }

    /// Synthesizes a structured [`crate::proto::AllCoreStateSummariesProto`] (`platforms_deepsea.jellyfish.xdb.tpu_telemetry.AllCoreStateSummaries`) capturing the active `PC`
    ///
    /// and `SyncFlag` wait state of this `TensorCore`.
    #[must_use]
    pub fn synthesize_stall_summary_proto(&self) -> crate::proto::AllCoreStateSummariesProto {
        let sync0 = self.sync_flags.first().copied().unwrap_or(0);
        let mut core_states = BTreeMap::new();
        core_states.insert(
            0,
            crate::proto::CoreStallSummaryProto {
                core_id: Some(crate::proto::TelemetryCoreIdentifierProto {
                    global_core_id: Some(0),
                    chip_id: Some(0),
                    core_on_chip: None,
                }),
                xdb_server_running: Some(false),
                error_message: Some(format!("pc={:#06x} sync0={sync0}", self.pc)),
                ..crate::proto::CoreStallSummaryProto::default()
            },
        );
        crate::proto::AllCoreStateSummariesProto {
            core_states,
            artifact_metadata: Some(crate::proto::StallArtifactMetadataProto {
                harvest_start_time_unix_micros: Some(1_762_600_000_000_000),
                harvest_end_time_unix_micros: Some(1_762_600_000_000_500),
                hostname: Some(String::from("tpu-node-0")),
                ..crate::proto::StallArtifactMetadataProto::default()
            }),
        }
    }

    /// Steps a lowered [`crate::compiler::TpuInstructionBundle`] inside this [`TpuCoreVmState`] (`DeepSeaVm`),
    ///
    /// decoding and stepping the [`crate::compiler::LloBundle`] across `S0`, `V0`, `M0`, `X0`, and `D0` functional units, stepping nested `While` / `Conditional` / `Call` sub-computation VLIW streams when present, and returning the resulting output tile bytes stored in `vreg_tiles` and `vmem_allocations`.
    ///
    /// # Arguments
    ///
    /// * `bundle` - Lowered [`crate::compiler::TpuInstructionBundle`] to step.
    /// * `default_elem_type` - Default [`ElementType`] if `bundle.attrs.output_shape` is `None`.
    /// * `operands` - Slice of input operand byte buffers from `vreg_tiles` / `vmem_allocations`.
    pub fn step_bundle_with_attrs(
        &mut self,
        bundle: &TpuInstructionBundle,
        default_elem_type: ElementType,
        operands: &[&[u8]],
    ) -> Vec<u8> {
        const ARCH_TILE_PREVIEW_BYTES: usize = 256;
        let bundle_elem_type = bundle
            .attrs
            .output_shape
            .as_ref()
            .map_or(default_elem_type, |s| s.element_type);
        let mut oversized_operand = false;
        for (&slot, &op_bytes) in bundle.operand_slots.iter().zip(operands.iter()) {
            #[allow(clippy::cast_possible_truncation)]
            let reg_key = (slot & 255) as u8;
            if op_bytes.len() > ARCH_TILE_PREVIEW_BYTES {
                oversized_operand = true;
            }
            let preview = op_bytes
                .get(..op_bytes.len().min(ARCH_TILE_PREVIEW_BYTES))
                .unwrap_or(&[]);
            self.vreg_tiles.insert(reg_key, preview.to_vec());
            self.vreg_2d_file
                .insert(reg_key, VregTile2D::from_bytes(preview, 0xFF));
        }
        if let Some(&rhs_bytes) = operands.last() {
            let preview = rhs_bytes
                .get(..rhs_bytes.len().min(ARCH_TILE_PREVIEW_BYTES))
                .unwrap_or(&[]);
            self.mxu_weights = bundle_elem_type.unpack_to_f64_vec(preview);
        }
        for sub_prog in &bundle.attrs.sub_computations {
            for sub_b in sub_prog {
                let sub_arch = sub_b.encode_architectural_bundle();
                self.pc = sub_b.pc_offset;
                self.step_vliw_bundle(&sub_arch);
            }
        }
        let mut arch_bundle = bundle.encode_architectural_bundle();
        if oversized_operand {
            for mslot in &mut arch_bundle.matrix_slots {
                mslot.flags = 0;
                mslot.k_tiles = 0;
            }
        }
        self.pc = bundle.pc_offset;
        self.imem_attr_table.remove(&bundle.pc_offset);
        self.step_vliw_bundle(&arch_bundle);
        let evaluated = SimulatedTpuHal::eval_bundle_with_attrs(bundle, bundle_elem_type, operands);
        #[allow(clippy::cast_possible_truncation)]
        let dst_key = (bundle.output_slot & 255) as u8;
        let eval_preview = evaluated
            .get(..evaluated.len().min(ARCH_TILE_PREVIEW_BYTES))
            .unwrap_or(&[]);
        self.vreg_tiles.insert(dst_key, eval_preview.to_vec());
        self.vreg_2d_file
            .insert(dst_key, VregTile2D::from_bytes(eval_preview, 0xFF));
        evaluated
    }

    /// Computes the maximum register slot referenced across `bundles` and all nested `sub_computations`.
    ///
    /// # Arguments
    ///
    /// * `bundles` - Slice of [`crate::compiler::TpuInstructionBundle`]s.
    #[must_use]
    pub fn max_slot_in_bundles(bundles: &[TpuInstructionBundle]) -> usize {
        let mut mx = 0_usize;
        for b in bundles {
            mx = mx.max(b.output_slot + b.attrs.extra_output_shapes.len());
            for &s in &b.operand_slots {
                mx = mx.max(s);
            }
            for &s in &b.attrs.while_state_slots {
                mx = mx.max(s);
            }
            if let Some(cs) = b.attrs.while_cond_slot {
                mx = mx.max(cs);
            }
            for &s in &b.attrs.while_body_slots {
                mx = mx.max(s);
            }
            for &s in &b.attrs.conditional_result_slots {
                mx = mx.max(s);
            }
            for br in &b.attrs.branch_output_slots {
                for &s in br {
                    mx = mx.max(s);
                }
            }
            for sub in &b.attrs.sub_computations {
                mx = mx.max(Self::max_slot_in_bundles(sub));
            }
        }
        mx
    }

    /// Executes a nested `While` loop bundle over the shared flat `registers` file.
    ///
    /// # Arguments
    ///
    /// * `bundle` - `While` [`TpuInstructionBundle`] carrying condition and body sub-computations.
    /// * `default_elem_type` - Fallback element type.
    /// * `registers` - Mutable flat register file shared across outer and nested scopes.
    /// * `last_result` - Mutable tracker for the most recently produced buffer.
    pub(super) fn step_while_bundle(
        &mut self,
        bundle: &TpuInstructionBundle,
        default_elem_type: ElementType,
        registers: &mut [Vec<u8>],
        last_result: &mut Vec<u8>,
    ) {
        for (&st_slot, &in_slot) in bundle
            .attrs
            .while_state_slots
            .iter()
            .zip(bundle.operand_slots.iter())
        {
            let init_val = registers.get(in_slot).cloned().unwrap_or_default();
            if let Some(dst) = registers.get_mut(st_slot) {
                *dst = init_val;
            }
        }
        let cond_bundles = bundle
            .attrs
            .sub_computations
            .first()
            .map_or(&[][..], Vec::as_slice);
        let body_bundles = bundle
            .attrs
            .sub_computations
            .get(1)
            .map_or(&[][..], Vec::as_slice);
        for _ in 0..1024_usize {
            self.step_bundles_on_registers(cond_bundles, default_elem_type, registers, last_result);
            let keep_going = bundle
                .attrs
                .while_cond_slot
                .and_then(|cs| registers.get(cs))
                .is_some_and(|bytes| bytes.iter().any(|&b| b != 0));
            if !keep_going {
                break;
            }
            self.step_bundles_on_registers(body_bundles, default_elem_type, registers, last_result);
            let next_vals: Vec<Vec<u8>> = bundle
                .attrs
                .while_body_slots
                .iter()
                .map(|&bs| registers.get(bs).cloned().unwrap_or_default())
                .collect();
            for (&st_slot, next_val) in bundle.attrs.while_state_slots.iter().zip(next_vals) {
                last_result.clone_from(&next_val);
                if let Some(dst) = registers.get_mut(st_slot) {
                    *dst = next_val;
                }
            }
        }
    }

    /// Executes a nested `Conditional` branch bundle over the shared flat `registers` file.
    ///
    /// # Arguments
    ///
    /// * `bundle` - `Conditional` [`TpuInstructionBundle`] carrying branch sub-computations.
    /// * `default_elem_type` - Fallback element type.
    /// * `registers` - Mutable flat register file shared across outer and nested scopes.
    /// * `last_result` - Mutable tracker for the most recently produced buffer.
    pub(super) fn step_conditional_bundle(
        &mut self,
        bundle: &TpuInstructionBundle,
        default_elem_type: ElementType,
        registers: &mut [Vec<u8>],
        last_result: &mut Vec<u8>,
    ) {
        let sel_bytes = bundle
            .operand_slots
            .first()
            .and_then(|&s| registers.get(s))
            .map_or(&[][..], Vec::as_slice);
        let num_br = bundle.attrs.sub_computations.len();
        let branch_idx = if bundle.attrs.conditional_is_indexed {
            let sel_ty = bundle
                .attrs
                .input_shapes
                .first()
                .map_or(ElementType::S32, |s| s.element_type);
            let raw_i = sel_ty
                .unpack_to_i128_vec(sel_bytes)
                .first()
                .copied()
                .unwrap_or(0);
            if raw_i < 0 {
                num_br.saturating_sub(1)
            } else {
                let max_br = num_br.saturating_sub(1);
                usize::try_from(raw_i).unwrap_or(max_br).min(max_br)
            }
        } else if sel_bytes.iter().any(|&b| b != 0) {
            0
        } else {
            1.min(num_br.saturating_sub(1))
        };
        let chosen = bundle
            .attrs
            .sub_computations
            .get(branch_idx)
            .map_or(&[][..], Vec::as_slice);
        self.step_bundles_on_registers(chosen, default_elem_type, registers, last_result);
        if let Some(br_outs) = bundle.attrs.branch_output_slots.get(branch_idx) {
            let vals: Vec<Vec<u8>> = br_outs
                .iter()
                .map(|&s| registers.get(s).cloned().unwrap_or_default())
                .collect();
            for (&dst_s, val) in bundle.attrs.conditional_result_slots.iter().zip(vals) {
                last_result.clone_from(&val);
                if let Some(dst) = registers.get_mut(dst_s) {
                    *dst = val;
                }
            }
        }
    }

    /// Evaluates a slice of [`TpuInstructionBundle`]s over a shared flat `registers` slice,
    /// supporting nested `While` and `Conditional` sub-computations cleanly.
    ///
    /// # Arguments
    ///
    /// * `bundles` - Slice of instruction bundles to execute sequentially.
    /// * `default_elem_type` - Fallback element type.
    /// * `registers` - Mutable flat register file shared across outer and nested scopes.
    /// * `last_result` - Mutable tracker for the most recently produced buffer.
    pub fn step_bundles_on_registers(
        &mut self,
        bundles: &[TpuInstructionBundle],
        default_elem_type: ElementType,
        registers: &mut [Vec<u8>],
        last_result: &mut Vec<u8>,
    ) {
        for bundle in bundles {
            if bundle.opcode == crate::compiler::TpuOpCode::While
                && !bundle.attrs.while_state_slots.is_empty()
                && bundle.attrs.sub_computations.len() >= 2
            {
                self.step_while_bundle(bundle, default_elem_type, registers, last_result);
                continue;
            }
            if bundle.opcode == crate::compiler::TpuOpCode::Conditional
                && !bundle.attrs.conditional_result_slots.is_empty()
                && !bundle.attrs.sub_computations.is_empty()
            {
                self.step_conditional_bundle(bundle, default_elem_type, registers, last_result);
                continue;
            }
            let mut op_slices: Vec<&[u8]> = Vec::with_capacity(bundle.operand_slots.len());
            for &slot in &bundle.operand_slots {
                let slice = registers.get(slot).map_or(&[][..], Vec::as_slice);
                op_slices.push(slice);
            }
            if !bundle.attrs.extra_output_shapes.is_empty() {
                let multi_outs = SimulatedTpuHal::eval_multi_output_bundle_with_attrs(
                    bundle,
                    default_elem_type,
                    &op_slices,
                );
                for (offset, val) in multi_outs.into_iter().enumerate() {
                    last_result.clone_from(&val);
                    if let Some(dst) = registers.get_mut(bundle.output_slot + offset) {
                        *dst = val;
                    }
                }
                continue;
            }
            let evaluated = self.step_bundle_with_attrs(bundle, default_elem_type, &op_slices);
            if let Some(dst) = registers.get_mut(bundle.output_slot) {
                *dst = evaluated;
            } else {
                *last_result = evaluated;
            }
        }
    }

    /// Evaluates a slice of [`TpuInstructionBundle`]s over `registers` using pooled native [`TypedRegisterSlot`] lane buffers (`F32`, `I32`, `U32`, `F64`, `I64`,
    ///
    /// `Bytes`) to eliminate intermediate `u8 <-> f64` conversions across multi-device SPMD spans.
    ///
    /// # Arguments
    ///
    /// * `bundles` - Slice of instruction bundles to execute sequentially.
    /// * `default_elem_type` - Fallback element type.
    /// * `registers` - Mutable flat register file shared across SPMD barrier spans.
    /// * `last_result` - Mutable tracker for the most recently produced buffer.
    pub fn step_bundles_on_registers_typed(
        &mut self,
        bundles: &[TpuInstructionBundle],
        default_elem_type: ElementType,
        registers: &mut [Vec<u8>],
        last_result: &mut Vec<u8>,
    ) {
        ExecutionScratchPool::with_thread_local(|pool| {
            let mut typed_regs: Vec<TypedRegisterSlot> = registers
                .iter_mut()
                .map(|r| TypedRegisterSlot::Bytes(std::mem::take(r)))
                .collect();
            self.step_typed_bundle_list(
                bundles,
                default_elem_type,
                &mut typed_regs,
                pool,
                last_result,
            );
            for (dst, slot) in registers.iter_mut().zip(typed_regs) {
                *dst = slot.into_le_bytes_vec(pool);
            }
        });
    }

    /// Evaluates a contiguous span of [`TpuInstructionBundle`]s directly on an already-live [`TypedRegisterSlot`] register slice using the thread-local
    ///
    /// [`ExecutionScratchPool`], keeping `F32` / integer register vectors resident across multi-collective SPMD barriers.
    ///
    /// # Arguments
    ///
    /// * `bundles` - Contiguous instruction bundle span to evaluate.
    /// * `base_b_idx` - Global bundle start index of `bundles` within the parent schedule.
    /// * `default_elem_type` - Fallback [`ElementType`].
    /// * `typed_regs` - Mutable [`TypedRegisterSlot`] register slice kept live across spans.
    /// * `last_result` - Mutable fallback output byte buffer.
    /// * `slot_last_uses` - Optional per-slot global final-consumer bundle index table.
    pub fn step_bundles_on_typed_registers_span(
        &mut self,
        bundles: &[TpuInstructionBundle],
        base_b_idx: usize,
        default_elem_type: ElementType,
        typed_regs: &mut [TypedRegisterSlot],
        last_result: &mut Vec<u8>,
        slot_last_uses: Option<&[usize]>,
    ) {
        ExecutionScratchPool::with_thread_local(|pool| {
            self.step_typed_bundle_list_with_liveness(
                bundles,
                default_elem_type,
                typed_regs,
                pool,
                last_result,
                slot_last_uses.map(|lu| (base_b_idx, lu)),
            );
        });
    }

    /// Writes `new_slot` into `typed_regs[dst_slot]`, recycling any previous slot buffer into `pool`.
    ///
    /// # Arguments
    ///
    /// * `typed_regs` - Mutable slice of active [`TypedRegisterSlot`] registers.
    /// * `dst_slot` - Target register slot index.
    /// * `new_slot` - Newly computed [`TypedRegisterSlot`] value.
    /// * `pool` - [`ExecutionScratchPool`] receiving overwritten buffers.
    pub(super) fn store_typed_slot(
        typed_regs: &mut [TypedRegisterSlot],
        dst_slot: usize,
        new_slot: TypedRegisterSlot,
        pool: &mut ExecutionScratchPool,
    ) {
        if let Some(dst) = typed_regs.get_mut(dst_slot) {
            let old = std::mem::replace(dst, new_slot);
            pool.recycle_slot(old);
        } else {
            pool.recycle_slot(new_slot);
        }
    }

    /// Reads a 32-bit little-endian word at `word_idx` from any [`TypedRegisterSlot`] variant
    /// without mutating or allocating.
    ///
    /// # Arguments
    ///
    /// * `slot` - Source [`TypedRegisterSlot`].
    /// * `word_idx` - 32-bit word offset within `slot`.
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    pub(super) fn read_typed_reg_u32_word(slot: &TypedRegisterSlot, word_idx: usize) -> u32 {
        match slot {
            TypedRegisterSlot::U32(v) => v.get(word_idx).copied().unwrap_or(0),
            TypedRegisterSlot::I32(v) => v.get(word_idx).copied().unwrap_or(0) as u32,
            TypedRegisterSlot::F32(v) => v.get(word_idx).copied().unwrap_or(0.0).to_bits(),
            TypedRegisterSlot::I64(v) => {
                let raw = v.get(word_idx / 2).copied().unwrap_or(0) as u64;
                if (word_idx & 1) == 1 {
                    (raw >> 32) as u32
                } else {
                    raw as u32
                }
            }
            TypedRegisterSlot::F64(v) => {
                let raw = v.get(word_idx / 2).copied().unwrap_or(0.0).to_bits();
                if (word_idx & 1) == 1 {
                    (raw >> 32) as u32
                } else {
                    raw as u32
                }
            }
            TypedRegisterSlot::Bytes(b) => {
                let start = word_idx * 4;
                b.get(start..start + 4)
                    .and_then(|s| <[u8; 4]>::try_from(s).ok())
                    .map_or(0, u32::from_le_bytes)
            }
        }
    }

    /// Returns `true` if `slot` holds an 8-byte scalar (e.g. `S64` / `U64` seed).
    ///
    /// # Arguments
    ///
    /// * `slot` - Source [`TypedRegisterSlot`].
    pub(super) fn typed_reg_is_64bit_seed(slot: &TypedRegisterSlot) -> bool {
        match slot {
            TypedRegisterSlot::I64(v) => !v.is_empty(),
            TypedRegisterSlot::F64(v) => !v.is_empty(),
            TypedRegisterSlot::Bytes(b) => b.len() >= 8,
            TypedRegisterSlot::U32(v) => v.len() >= 2,
            TypedRegisterSlot::I32(v) => v.len() >= 2,
            TypedRegisterSlot::F32(v) => v.len() >= 2,
        }
    }

    /// Decodes a `[u32; 2]` Threefry/Philox key directly from [`TypedRegisterSlot`] operands.
    ///
    /// # Arguments
    ///
    /// * `key_mode` - [`crate::compiler::PrngKeyInputMode`] specifying key operand layout.
    /// * `operand_slots` - Bundle operand slot indices.
    /// * `typed_regs` - Active [`TypedRegisterSlot`] register slice.
    pub(super) fn decode_prng_key_typed(
        key_mode: crate::compiler::PrngKeyInputMode,
        operand_slots: &[usize],
        typed_regs: &[TypedRegisterSlot],
    ) -> [u32; 2] {
        let s0 = operand_slots.first().and_then(|&i| typed_regs.get(i));
        match key_mode {
            crate::compiler::PrngKeyInputMode::ScalarSeed => s0.map_or([0, 0], |reg0| {
                if Self::typed_reg_is_64bit_seed(reg0) {
                    [
                        Self::read_typed_reg_u32_word(reg0, 1),
                        Self::read_typed_reg_u32_word(reg0, 0),
                    ]
                } else {
                    [0_u32, Self::read_typed_reg_u32_word(reg0, 0)]
                }
            }),
            crate::compiler::PrngKeyInputMode::PackedKey2xU32 => s0.map_or([0, 0], |reg0| {
                [
                    Self::read_typed_reg_u32_word(reg0, 0),
                    Self::read_typed_reg_u32_word(reg0, 1),
                ]
            }),
            crate::compiler::PrngKeyInputMode::SplitKeyWords => {
                let w0 = s0.map_or(0, |r| Self::read_typed_reg_u32_word(r, 0));
                let w1 = operand_slots
                    .get(1)
                    .and_then(|&i| typed_regs.get(i))
                    .map_or(0, |r| Self::read_typed_reg_u32_word(r, 0));
                [w0, w1]
            }
        }
    }
}
