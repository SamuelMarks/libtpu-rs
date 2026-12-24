//! Unelided full-matrix systolic `MXU` schedules and `FlashAttention` backward VLIW plans.

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

impl SwingModuloPipeliner {
    /// Schedules a double-buffered HBM <-> VMEM ping-pong `AsyncDmaSlot` + `MXU0..3` VLIW pipeline for an un-elided (`--xla_tpu_disable_dead_output_elision=true`)
    ///
    /// `[M, K] x [K, N] -> [M, N]` full-matrix contraction across `active_chips` chips (`TC0` + `TC1` where present).
    ///
    /// Overlaps `Tile(t + 1)` HBM -> VMEM `A`/`B` prefetch (`prefetch_sync_flag`) and `Tile(t - 1)`
    /// VMEM -> HBM `C` writeback (`writeback_sync_flag`) with `Tile(t)` `MXU0..3` systolic accumulation
    /// (`BF16` -> `F32` or `F8E4M3FN` / `F8E5M2` -> `F32`), and encodes native VLIW bundles via
    /// [`encode_bundle_for_generation`].
    ///
    /// # Arguments
    ///
    /// * `m` - LHS row dimension (`>= 1`).
    /// * `n` - RHS column dimension (`>= 1`).
    /// * `k` - Contracting inner dimension (`>= 1`).
    /// * `operand_dtype` - Systolic input element type (`BF16`, `F8E4M3FN`, `F8E5M2`, `F32`).
    /// * `active_chips` - Number of physical chips partitioning the output grid (`1..=8`).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::LloSchedulingError`] if any matrix dimension or `active_chips` is `0`.
    #[allow(clippy::too_many_lines)]
    pub fn schedule_unelided_full_matrix_gemm(
        &self,
        m: usize,
        n: usize,
        k: usize,
        operand_dtype: ElementType,
        active_chips: u8,
    ) -> LibTpuResult<UnelidedFullMatrixPipelinePlan> {
        if m == 0 || n == 0 || k == 0 || active_chips == 0 {
            return Err(LibTpuError::LloSchedulingError {
                bundle_pc: 0,
                slot_name: "MXU0",
                reason: format!(
                    "Un-elided full-matrix GEMM requires positive M/N/K and active_chips (got M={m}, N={n}, K={k}, chips={active_chips})"
                ),
            });
        }
        let tile_dim: usize = if matches!(self.generation, TpuGeneration::V6e | TpuGeneration::V7x)
        {
            256
        } else {
            128
        };
        let m_tiles = m.div_ceil(tile_dim);
        let n_tiles = n.div_ceil(tile_dim);
        let output_tile_count = m_tiles.saturating_mul(n_tiles);
        let k_tile_steps = k.div_ceil(tile_dim);
        let tensor_cores_per_chip =
            u8::try_from(self.generation.tensor_cores_per_chip().clamp(1, 2)).unwrap_or(1);
        let tiles_per_chip = output_tile_count.div_ceil(usize::from(active_chips));
        let tc0_output_tiles = tiles_per_chip.div_ceil(usize::from(tensor_cores_per_chip));
        let tc1_output_tiles = tiles_per_chip.saturating_sub(tc0_output_tiles);
        let accumulation_order =
            if matches!(self.generation, TpuGeneration::V6e | TpuGeneration::V7x) {
                AccumulationTreeOrder::SystolicTile256
            } else {
                AccumulationTreeOrder::SystolicTile128
            };
        let prefetch_sync_flag: SyncFlagIndex = SyncFlagId(1);
        let writeback_sync_flag: SyncFlagIndex = SyncFlagId(2);
        let prefetch_b_sync_flag: SyncFlagIndex = SyncFlagId(3);
        let mxu_cap = self.generation.mxu_count_per_core().clamp(1, 4);
        let mxu_units = [
            LloFunctionalUnit::MatrixMxu0,
            LloFunctionalUnit::MatrixMxu1,
            LloFunctionalUnit::MatrixMxu2,
            LloFunctionalUnit::MatrixMxu3,
        ];

        let mut ops = Vec::with_capacity((mxu_cap as usize) + 2);
        // Stage A: Tile(t + 1) HBM -> VMEM ping-pong A/B prefetch DMA
        ops.push(LloMicroOp {
            id: 0,
            llo_opcode: LloOpcodeProto::OpcodeNone,
            tpu_opcode: TpuOpCode::Identity,
            unit: LloFunctionalUnit::AsyncDma,
            element_type: operand_dtype,
            predicate: None,
            negate_predicate: false,
            defs: vec![
                LloRegOperand::Virtual {
                    id: 2,
                    class: LloRegClass::Vreg,
                },
                LloRegOperand::PhysicalSyncFlag(prefetch_sync_flag),
            ],
            uses: Vec::new(),
            imm_value: u64::from(prefetch_sync_flag.0),
            latency_cycles: LloFunctionalUnit::AsyncDma.default_latency_cycles(self.generation),
            memory_space: 0,
            hlo_source_name: String::from("dma.hbm_to_vmem.prefetch_next_tile"),
        });

        // Stage B: Tile(t) MXU0..3 systolic accumulation (BF16 / FP8 -> F32 accumulator)
        for u_idx in 0..mxu_cap {
            let unit = mxu_units
                .get(u_idx as usize)
                .copied()
                .unwrap_or(LloFunctionalUnit::MatrixMxu0);
            ops.push(LloMicroOp {
                id: u_idx + 1,
                llo_opcode: LloOpcodeProto::OpcodeNone,
                tpu_opcode: TpuOpCode::DotGeneralF32,
                unit,
                element_type: operand_dtype,
                predicate: None,
                negate_predicate: false,
                defs: vec![LloRegOperand::Virtual {
                    id: u_idx,
                    class: LloRegClass::Mreg,
                }],
                uses: vec![
                    LloRegOperand::Virtual {
                        id: 0,
                        class: LloRegClass::Vreg,
                    },
                    LloRegOperand::Virtual {
                        id: 1,
                        class: LloRegClass::Vreg,
                    },
                ],
                imm_value: u64::try_from(tile_dim).unwrap_or(128),
                latency_cycles: unit.default_latency_cycles(self.generation),
                memory_space: 1,
                hlo_source_name: format!("mxu.unelided_contract_{}", unit.slot_name()),
            });
        }

        // Stage C: Tile(t - 1) VMEM -> HBM C output tile writeback DMA
        ops.push(LloMicroOp {
            id: mxu_cap + 1,
            llo_opcode: LloOpcodeProto::OpcodeNone,
            tpu_opcode: TpuOpCode::Identity,
            unit: LloFunctionalUnit::AsyncDma,
            element_type: ElementType::F32,
            predicate: None,
            negate_predicate: false,
            defs: vec![LloRegOperand::PhysicalSyncFlag(writeback_sync_flag)],
            uses: vec![LloRegOperand::Virtual {
                id: 0,
                class: LloRegClass::Mreg,
            }],
            imm_value: u64::from(writeback_sync_flag.0),
            latency_cycles: LloFunctionalUnit::AsyncDma.default_latency_cycles(self.generation),
            memory_space: 1,
            hlo_source_name: String::from("dma.vmem_to_hbm.writeback_prev_tile"),
        });

        let loop_block = LloBasicBlock {
            label: format!("unelided_gemm_{m}x{n}x{k}"),
            is_loop_body: true,
            trip_count: Some(u32::try_from(k_tile_steps).unwrap_or(1)),
            ops,
        };
        let pipelined_loop = self.pipeline_loop(&loop_block)?;
        let ir = LloIr {
            module_name: format!("unelided_full_matrix_{m}x{n}x{k}"),
            generation: self.generation,
            blocks: vec![LloBasicBlock {
                label: String::from("steady_state_kernel"),
                is_loop_body: true,
                trip_count: Some(u32::try_from(output_tile_count).unwrap_or(1)),
                ops: pipelined_loop.kernel_ops.clone(),
            }],
            next_vreg_id: 16,
        };
        let packed = LloVliwBundlePacker::new(self.generation).pack_ir(&ir);
        let mut encoded_isa_bitstream = Vec::with_capacity(packed.bundles.len() * 64);
        for b in &packed.bundles {
            encoded_isa_bitstream
                .extend_from_slice(&encode_bundle_for_generation(self.generation, b));
        }

        let rows_per_chip = m.div_ceil(usize::from(active_chips));
        let spatial_split_mode = if tensor_cores_per_chip >= 2 && rows_per_chip > 1 {
            TensorCoreSpatialSplitMode::DualCoreSplitM
        } else if tensor_cores_per_chip >= 2 && n > 1 {
            TensorCoreSpatialSplitMode::DualCoreSplitN
        } else {
            TensorCoreSpatialSplitMode::SingleCoreFullMatrix
        };
        let vmem_buffer_depth: u8 = if output_tile_count >= 3 && k_tile_steps >= 2 {
            3
        } else {
            2
        };

        Ok(UnelidedFullMatrixPipelinePlan {
            generation: self.generation,
            m,
            n,
            k,
            operand_dtype,
            tile_dim,
            output_tile_count,
            k_tile_steps,
            tensor_cores_per_chip,
            spatial_split_mode,
            vmem_buffer_depth,
            tc0_output_tiles,
            tc1_output_tiles,
            dma_ring_channels: [0, 1, 2],
            epilogue_kind: UnelidedVpuEpilogueKind::None,
            downcast_kind: UnelidedOutputDowncastKind::KeepF32,
            accumulation_order,
            active_chips,
            max_bar_vmas_per_chip: 2,
            prefetch_sync_flag,
            prefetch_b_sync_flag,
            writeback_sync_flag,
            pipelined_loop,
            packed_bundles: packed.bundles,
            encoded_isa_bitstream,
        })
    }

    /// Schedules a dual-channel (`AsyncDmaSlot` channels `0` & `1` for `A[mc, kc]` and `B[kc, nc]`,
    ///
    /// channel `2` for `C[mc, nc]` writeback) software-pipelined un-elided `[M, K] x [K, N]` contraction spatially partitioned across `TC0` + `TC1` with fused VMEM VPU `epilogue_kind` and `downcast_kind`.
    ///
    /// # Arguments
    ///
    /// * `m` - LHS row dimension (`>= 1`).
    /// * `n` - RHS column dimension (`>= 1`).
    /// * `k` - Contracting inner dimension (`>= 1`).
    /// * `operand_dtype` - Systolic input element type (`BF16`, `F8E4M3FN`, `F8E5M2`, `F32`).
    /// * `active_chips` - Number of physical chips partitioning the output grid (`1..=8`).
    /// * `epilogue_kind` - Fused VMEM [`UnelidedVpuEpilogueKind`] (`BiasAdd`, `Relu`, `Gelu`, `Silu`, etc.).
    /// * `downcast_kind` - Fused VMEM [`UnelidedOutputDowncastKind`] (`KeepF32`, `RneBf16`, `StochasticBf16`, `RneF8E4M3Fn`).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::LloSchedulingError`] if any matrix dimension or `active_chips` is `0`.
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    pub fn schedule_unelided_full_matrix_gemm_with_epilogue(
        &self,
        m: usize,
        n: usize,
        k: usize,
        operand_dtype: ElementType,
        active_chips: u8,
        epilogue_kind: UnelidedVpuEpilogueKind,
        downcast_kind: UnelidedOutputDowncastKind,
    ) -> LibTpuResult<UnelidedFullMatrixPipelinePlan> {
        let mut base_plan =
            self.schedule_unelided_full_matrix_gemm(m, n, k, operand_dtype, active_chips)?;
        base_plan.epilogue_kind = epilogue_kind;
        base_plan.downcast_kind = downcast_kind;

        let mut ops = Vec::with_capacity(base_plan.pipelined_loop.kernel_ops.len() + 3);
        // Channel 0: A[mc, kc] HBM -> VMEM ping-pong prefetch
        ops.push(LloMicroOp {
            id: 0,
            llo_opcode: LloOpcodeProto::OpcodeNone,
            tpu_opcode: TpuOpCode::Identity,
            unit: LloFunctionalUnit::AsyncDma,
            element_type: operand_dtype,
            predicate: None,
            negate_predicate: false,
            defs: vec![
                LloRegOperand::Virtual {
                    id: 2,
                    class: LloRegClass::Vreg,
                },
                LloRegOperand::PhysicalSyncFlag(base_plan.prefetch_sync_flag),
            ],
            uses: Vec::new(),
            imm_value: 0,
            latency_cycles: LloFunctionalUnit::AsyncDma.default_latency_cycles(self.generation),
            memory_space: 0,
            hlo_source_name: String::from("dma.ch0.hbm_to_vmem.prefetch_a"),
        });
        // Channel 1: B[kc, nc] HBM -> VMEM ping-pong prefetch
        ops.push(LloMicroOp {
            id: 1,
            llo_opcode: LloOpcodeProto::OpcodeNone,
            tpu_opcode: TpuOpCode::Identity,
            unit: LloFunctionalUnit::AsyncDma,
            element_type: operand_dtype,
            predicate: None,
            negate_predicate: false,
            defs: vec![
                LloRegOperand::Virtual {
                    id: 3,
                    class: LloRegClass::Vreg,
                },
                LloRegOperand::PhysicalSyncFlag(base_plan.prefetch_b_sync_flag),
            ],
            uses: Vec::new(),
            imm_value: 1,
            latency_cycles: LloFunctionalUnit::AsyncDma.default_latency_cycles(self.generation),
            memory_space: 0,
            hlo_source_name: String::from("dma.ch1.hbm_to_vmem.prefetch_b"),
        });

        let mxu_cap = self.generation.mxu_count_per_core().clamp(1, 4);
        let mxu_units = [
            LloFunctionalUnit::MatrixMxu0,
            LloFunctionalUnit::MatrixMxu1,
            LloFunctionalUnit::MatrixMxu2,
            LloFunctionalUnit::MatrixMxu3,
        ];
        let mut next_id = 2_u32;
        for u_idx in 0..mxu_cap {
            let unit = mxu_units
                .get(u_idx as usize)
                .copied()
                .unwrap_or(LloFunctionalUnit::MatrixMxu0);
            ops.push(LloMicroOp {
                id: next_id,
                llo_opcode: LloOpcodeProto::OpcodeNone,
                tpu_opcode: TpuOpCode::DotGeneralF32,
                unit,
                element_type: operand_dtype,
                predicate: None,
                negate_predicate: false,
                defs: vec![LloRegOperand::Virtual {
                    id: u_idx,
                    class: LloRegClass::Mreg,
                }],
                uses: vec![
                    LloRegOperand::Virtual {
                        id: 2,
                        class: LloRegClass::Vreg,
                    },
                    LloRegOperand::Virtual {
                        id: 3,
                        class: LloRegClass::Vreg,
                    },
                ],
                imm_value: u64::try_from(base_plan.tile_dim).unwrap_or(128),
                latency_cycles: unit.default_latency_cycles(self.generation),
                memory_space: 1,
                hlo_source_name: format!("mxu.unelided_contract_{}", unit.slot_name()),
            });
            next_id += 1;
        }

        let vpu_opcode_opt = match epilogue_kind {
            UnelidedVpuEpilogueKind::None => None,
            UnelidedVpuEpilogueKind::BiasAdd => Some(TpuOpCode::AddF32),
            UnelidedVpuEpilogueKind::Relu | UnelidedVpuEpilogueKind::BiasRelu => {
                Some(TpuOpCode::MaxF32)
            }
            UnelidedVpuEpilogueKind::Gelu
            | UnelidedVpuEpilogueKind::BiasGelu
            | UnelidedVpuEpilogueKind::Silu
            | UnelidedVpuEpilogueKind::BiasSilu => Some(TpuOpCode::TanhF32),
        };
        if let Some(vpu_opcode) = vpu_opcode_opt {
            ops.push(LloMicroOp {
                id: next_id,
                llo_opcode: LloOpcodeProto::OpcodeNone,
                tpu_opcode: vpu_opcode,
                unit: LloFunctionalUnit::Vector0,
                element_type: ElementType::F32,
                predicate: None,
                negate_predicate: false,
                defs: vec![LloRegOperand::Virtual {
                    id: 8,
                    class: LloRegClass::Vreg,
                }],
                uses: vec![LloRegOperand::Virtual {
                    id: 0,
                    class: LloRegClass::Mreg,
                }],
                imm_value: u64::from(epilogue_kind as u8),
                latency_cycles: LloFunctionalUnit::Vector0.default_latency_cycles(self.generation),
                memory_space: 1,
                hlo_source_name: format!("vpu.epilogue.{epilogue_kind}"),
            });
            next_id += 1;
        }

        let out_ty_opt = match downcast_kind {
            UnelidedOutputDowncastKind::KeepF32 => None,
            UnelidedOutputDowncastKind::RneBf16 | UnelidedOutputDowncastKind::StochasticBf16 => {
                Some(ElementType::Bf16)
            }
            UnelidedOutputDowncastKind::RneF8E4M3Fn => Some(ElementType::F8E4M3Fn),
        };
        if let Some(out_ty) = out_ty_opt {
            ops.push(LloMicroOp {
                id: next_id,
                llo_opcode: LloOpcodeProto::OpcodeNone,
                tpu_opcode: TpuOpCode::Convert,
                unit: LloFunctionalUnit::Vector1,
                element_type: out_ty,
                predicate: None,
                negate_predicate: false,
                defs: vec![LloRegOperand::Virtual {
                    id: 9,
                    class: LloRegClass::Vreg,
                }],
                uses: vec![LloRegOperand::Virtual {
                    id: 8,
                    class: LloRegClass::Vreg,
                }],
                imm_value: u64::from(downcast_kind as u8),
                latency_cycles: LloFunctionalUnit::Vector1.default_latency_cycles(self.generation),
                memory_space: 1,
                hlo_source_name: format!("vpu.downcast.{downcast_kind}"),
            });
            next_id += 1;
        }

        // Channel 2: C[mc, nc] VMEM -> HBM writeback
        ops.push(LloMicroOp {
            id: next_id,
            llo_opcode: LloOpcodeProto::OpcodeNone,
            tpu_opcode: TpuOpCode::Identity,
            unit: LloFunctionalUnit::AsyncDma,
            element_type: ElementType::F32,
            predicate: None,
            negate_predicate: false,
            defs: vec![LloRegOperand::PhysicalSyncFlag(
                base_plan.writeback_sync_flag,
            )],
            uses: vec![LloRegOperand::Virtual {
                id: 0,
                class: LloRegClass::Mreg,
            }],
            imm_value: 2,
            latency_cycles: LloFunctionalUnit::AsyncDma.default_latency_cycles(self.generation),
            memory_space: 1,
            hlo_source_name: String::from("dma.ch2.vmem_to_hbm.writeback_c"),
        });

        let loop_block = LloBasicBlock {
            label: format!("unelided_gemm_epilogue_{m}x{n}x{k}"),
            is_loop_body: true,
            trip_count: Some(u32::try_from(base_plan.k_tile_steps).unwrap_or(1)),
            ops,
        };
        let pipelined_loop = self.pipeline_loop(&loop_block)?;
        let ir = LloIr {
            module_name: format!("unelided_epilogue_{m}x{n}x{k}"),
            generation: self.generation,
            blocks: vec![LloBasicBlock {
                label: String::from("steady_state_epilogue_kernel"),
                is_loop_body: true,
                trip_count: Some(u32::try_from(base_plan.output_tile_count).unwrap_or(1)),
                ops: pipelined_loop.kernel_ops.clone(),
            }],
            next_vreg_id: 16,
        };
        let packed = LloVliwBundlePacker::new(self.generation).pack_ir(&ir);
        let mut encoded_isa_bitstream = Vec::with_capacity(packed.bundles.len() * 64);
        for b in &packed.bundles {
            encoded_isa_bitstream
                .extend_from_slice(&encode_bundle_for_generation(self.generation, b));
        }
        base_plan.pipelined_loop = pipelined_loop;
        base_plan.packed_bundles = packed.bundles;
        base_plan.encoded_isa_bitstream = encoded_isa_bitstream;
        Ok(base_plan)
    }

    /// Schedules a triple-buffered (`3` rotating VMEM slots:
    ///
    /// `prefetch(t + 1)`, `compute(t)`, `writeback(t - 1)`) `AsyncDmaSlot` + `MXU0..3` bare-metal VLIW pipeline partitioned across [`TensorCoreSpatialSplitMode::DualCoreSplitM`] (`TC0` + `TC1` on `v4`/`v5p`/`v7x`) and all `4` `MXU0..3` systolic arrays (`v6e` `Ghostfish`).
    ///
    /// # Arguments
    ///
    /// * `m` - LHS row dimension (`>= 1`).
    /// * `n` - RHS column dimension (`>= 1`).
    /// * `k` - Contracting inner dimension (`>= 1`).
    /// * `operand_dtype` - Systolic input element type (`BF16`, `F8E4M3FN`, `F8E5M2`, `F32`).
    /// * `active_chips` - Number of physical chips partitioning the output grid (`1..=8`).
    /// * `epilogue_kind` - Fused VMEM [`UnelidedVpuEpilogueKind`].
    /// * `downcast_kind` - Fused VMEM [`UnelidedOutputDowncastKind`].
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::LloSchedulingError`] if any matrix dimension or `active_chips` is `0`.
    #[allow(clippy::too_many_arguments)]
    pub fn schedule_triple_buffered_bare_metal_gemm(
        &self,
        m: usize,
        n: usize,
        k: usize,
        operand_dtype: ElementType,
        active_chips: u8,
        epilogue_kind: UnelidedVpuEpilogueKind,
        downcast_kind: UnelidedOutputDowncastKind,
    ) -> LibTpuResult<UnelidedFullMatrixPipelinePlan> {
        let mut plan = self.schedule_unelided_full_matrix_gemm_with_epilogue(
            m,
            n,
            k,
            operand_dtype,
            active_chips,
            epilogue_kind,
            downcast_kind,
        )?;
        plan.vmem_buffer_depth = 3;
        Ok(plan)
    }

    /// Schedules a VLIW-packed `FlashAttentionGrad` backward loop tiling `(K_block, V_block)` in VMEM while recomputing `P_ij = exp2(Q_i @ K_j^T * log2_scale - LSE_i)` on
    ///
    /// `Vector0`/`Eup` and accumulating `(dV, dQ, dK)` across `Mxu0..3`.
    ///
    /// # Arguments
    ///
    /// * `q_seq_len` - Query sequence length `Q` (`>= 1`).
    /// * `kv_seq_len` - Key/value sequence length `K` (`>= 1`).
    /// * `head_dim` - Per-head feature width `D` (`>= 1`).
    /// * `operand_dtype` - Attention activation element type (`BF16`, `F8E4M3FN`, or `F32`).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::LloSchedulingError`] if any dimension is `0`.
    #[allow(clippy::too_many_lines)]
    pub fn schedule_flash_attention_backward_vliw(
        &self,
        q_seq_len: usize,
        kv_seq_len: usize,
        head_dim: usize,
        operand_dtype: ElementType,
    ) -> LibTpuResult<FlashAttentionBackwardVliwPlan> {
        if q_seq_len == 0 || kv_seq_len == 0 || head_dim == 0 {
            return Err(LibTpuError::LloSchedulingError {
                bundle_pc: 0,
                slot_name: "flash_attn_bwd_loop",
                reason: String::from("q_seq_len, kv_seq_len, and head_dim must all be >= 1"),
            });
        }
        let block_kv = 64_usize;
        let block_q = 64_usize;
        let kv_tiles = kv_seq_len.div_ceil(block_kv);
        let q_tiles = q_seq_len.div_ceil(block_q);
        let ops = vec![
            LloMicroOp {
                id: 0,
                llo_opcode: LloOpcodeProto::OpcodeNone,
                tpu_opcode: TpuOpCode::Identity,
                unit: LloFunctionalUnit::AsyncDma,
                element_type: operand_dtype,
                predicate: None,
                negate_predicate: false,
                defs: vec![LloRegOperand::PhysicalSyncFlag(SyncFlagId(1))],
                uses: vec![],
                imm_value: 0,
                latency_cycles: LloFunctionalUnit::AsyncDma.default_latency_cycles(self.generation),
                memory_space: 1,
                hlo_source_name: String::from("dma.prefetch_kv_block_vmem"),
            },
            LloMicroOp {
                id: 1,
                llo_opcode: LloOpcodeProto::OpcodeNone,
                tpu_opcode: TpuOpCode::DotGeneralF32,
                unit: LloFunctionalUnit::MatrixMxu0,
                element_type: ElementType::F32,
                predicate: None,
                negate_predicate: false,
                defs: vec![LloRegOperand::Virtual {
                    id: 0,
                    class: LloRegClass::Mreg,
                }],
                uses: vec![LloRegOperand::PhysicalSyncFlag(SyncFlagId(1))],
                imm_value: u64::try_from(head_dim).unwrap_or(64),
                latency_cycles: LloFunctionalUnit::MatrixMxu0
                    .default_latency_cycles(self.generation),
                memory_space: 1,
                hlo_source_name: String::from("mxu0.recompute_qk_scores"),
            },
            LloMicroOp {
                id: 2,
                llo_opcode: LloOpcodeProto::OpcodeNone,
                tpu_opcode: TpuOpCode::ExpF32,
                unit: LloFunctionalUnit::Vector0,
                element_type: ElementType::F32,
                predicate: None,
                negate_predicate: false,
                defs: vec![LloRegOperand::Virtual {
                    id: 1,
                    class: LloRegClass::Vreg,
                }],
                uses: vec![LloRegOperand::Virtual {
                    id: 0,
                    class: LloRegClass::Mreg,
                }],
                imm_value: 0,
                latency_cycles: LloFunctionalUnit::Vector0.default_latency_cycles(self.generation),
                memory_space: 1,
                hlo_source_name: String::from("vpu.exp2_lse_recompute_p_ij_and_ds_ij"),
            },
            LloMicroOp {
                id: 3,
                llo_opcode: LloOpcodeProto::OpcodeNone,
                tpu_opcode: TpuOpCode::DotGeneralF32,
                unit: LloFunctionalUnit::MatrixMxu1,
                element_type: ElementType::F32,
                predicate: None,
                negate_predicate: false,
                defs: vec![LloRegOperand::Virtual {
                    id: 2,
                    class: LloRegClass::Mreg,
                }],
                uses: vec![LloRegOperand::Virtual {
                    id: 1,
                    class: LloRegClass::Vreg,
                }],
                imm_value: u64::try_from(head_dim).unwrap_or(64),
                latency_cycles: LloFunctionalUnit::MatrixMxu1
                    .default_latency_cycles(self.generation),
                memory_space: 1,
                hlo_source_name: String::from("mxu1.accum_dv_dq_dk_gqa"),
            },
            LloMicroOp {
                id: 4,
                llo_opcode: LloOpcodeProto::OpcodeNone,
                tpu_opcode: TpuOpCode::Identity,
                unit: LloFunctionalUnit::AsyncDma,
                element_type: ElementType::F32,
                predicate: None,
                negate_predicate: false,
                defs: vec![LloRegOperand::PhysicalSyncFlag(SyncFlagId(2))],
                uses: vec![LloRegOperand::Virtual {
                    id: 2,
                    class: LloRegClass::Mreg,
                }],
                imm_value: 2,
                latency_cycles: LloFunctionalUnit::AsyncDma.default_latency_cycles(self.generation),
                memory_space: 1,
                hlo_source_name: String::from("dma.writeback_dq_dk_dv_hbm"),
            },
        ];
        let loop_block = LloBasicBlock {
            label: format!("flash_attn_bwd_{q_seq_len}x{kv_seq_len}x{head_dim}"),
            is_loop_body: true,
            trip_count: Some(u32::try_from(kv_tiles.saturating_mul(q_tiles)).unwrap_or(1)),
            ops,
        };
        let pipelined_loop = self.pipeline_loop(&loop_block)?;
        let ir = LloIr {
            module_name: format!("flash_attn_bwd_vliw_{q_seq_len}x{kv_seq_len}"),
            generation: self.generation,
            blocks: vec![LloBasicBlock {
                label: String::from("steady_state_flash_attn_bwd"),
                is_loop_body: true,
                trip_count: Some(u32::try_from(kv_tiles).unwrap_or(1)),
                ops: pipelined_loop.kernel_ops.clone(),
            }],
            next_vreg_id: 8,
        };
        let packed = LloVliwBundlePacker::new(self.generation).pack_ir(&ir);
        let mut encoded_isa_bitstream = Vec::with_capacity(packed.bundles.len() * 64);
        for b in &packed.bundles {
            encoded_isa_bitstream
                .extend_from_slice(&encode_bundle_for_generation(self.generation, b));
        }
        Ok(FlashAttentionBackwardVliwPlan {
            generation: self.generation,
            q_tiles,
            kv_tiles,
            pipelined_loop,
            packed_bundles: packed.bundles,
            encoded_isa_bitstream,
        })
    }

    /// Resolves the hardware [`crate::types::MxuSystolicIslandMask`] unlocked on
    /// `HibSiliconSecurityState::AuthenticatedBareMetal` / `PreUngatedWarmSilicon` for `self.generation`.
    #[must_use]
    pub const fn generation_mxu_island_mask(&self) -> crate::types::MxuSystolicIslandMask {
        match self.generation {
            TpuGeneration::V2 | TpuGeneration::V4Lite | TpuGeneration::V5e => {
                crate::types::MxuSystolicIslandMask::DUAL_MXU
            }
            TpuGeneration::V3
            | TpuGeneration::V4
            | TpuGeneration::V5p
            | TpuGeneration::V6e
            | TpuGeneration::V7x => crate::types::MxuSystolicIslandMask::QUAD_MXU,
        }
    }

    /// Schedules a triple-buffered `AsyncDmaSlot` HBM <-> VMEM `DeepSea` VLIW contraction across
    /// all unlocked [`crate::types::MxuSystolicIslandMask`] systolic arrays (`MXU0..MXU3` `256x256`
    /// on Trillium `v6e` and Ironwood `v7x`; dual-`TensorCore` `128x128` `TC0`+`TC1` on `v4`/`v5p`).
    ///
    /// # Arguments
    ///
    /// * `m` - LHS outer row dimension (`>= 1`).
    /// * `n` - RHS outer column dimension (`>= 1`).
    /// * `k` - Shared contracting dimension (`>= 1`).
    /// * `operand_dtype` - Systolic operand element type (`BF16`, `F8E4M3FN`, `F8E5M2`, `F32`).
    /// * `active_chips` - Number of physical chips partitioning the output grid (`1..=8`).
    /// * `epilogue_kind` - Fused VMEM [`UnelidedVpuEpilogueKind`].
    /// * `downcast_kind` - Fused VMEM [`UnelidedOutputDowncastKind`].
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::LloSchedulingError`] if any matrix dimension or `active_chips` is `0`.
    #[allow(clippy::too_many_arguments)]
    pub fn schedule_quad_mxu_authenticated_gemm(
        &self,
        m: usize,
        n: usize,
        k: usize,
        operand_dtype: ElementType,
        active_chips: u8,
        epilogue_kind: UnelidedVpuEpilogueKind,
        downcast_kind: UnelidedOutputDowncastKind,
    ) -> LibTpuResult<(
        UnelidedFullMatrixPipelinePlan,
        crate::types::MxuSystolicIslandMask,
    )> {
        let mut plan = self.schedule_triple_buffered_bare_metal_gemm(
            m,
            n,
            k,
            operand_dtype,
            active_chips,
            epilogue_kind,
            downcast_kind,
        )?;
        plan.vmem_buffer_depth = 3;
        plan.max_bar_vmas_per_chip = 2;
        Ok((plan, self.generation_mxu_island_mask()))
    }
}
