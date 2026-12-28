//! 2D `[8, 128]` vector register tiles, `TpuCoreVmState` definition, and VLIW bundle stepper.

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

/// Physical `8 sublanes x 128 lanes` 32-bit word vector register tile (`VregTile2D`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VregTile2D {
    /// Two-dimensional `[8 sublanes, 128 lanes]` 32-bit lane words (`4,096` bytes total).
    pub words: [[u32; 128]; 8],
    /// Sublane active mask (`8` bits, one per sublane `0..8`).
    pub sublane_mask: u8,
}

impl Default for VregTile2D {
    fn default() -> Self {
        Self::new()
    }
}

impl VregTile2D {
    /// Creates a zero-initialized `[8, 128]` [`VregTile2D`] with all 8 sublanes enabled (`0xFF`).
    #[must_use]
    pub const fn new() -> Self {
        Self {
            words: [[0_u32; 128]; 8],
            sublane_mask: 0xFF,
        }
    }

    /// Unpacks a raw byte slice into a `[8, 128]` [`VregTile2D`].
    ///
    /// # Arguments
    ///
    /// * `bytes` - Little-endian tile byte slice.
    /// * `sublane_mask` - Active 8-bit sublane mask.
    #[must_use]
    pub fn from_bytes(bytes: &[u8], sublane_mask: u8) -> Self {
        let mut tile = Self {
            words: [[0_u32; 128]; 8],
            sublane_mask,
        };
        for (word_idx, chunk) in bytes.chunks_exact(4).take(8 * 128).enumerate() {
            let mut b4 = [0_u8; 4];
            b4.copy_from_slice(chunk);
            let sublane = word_idx / 128;
            let lane = word_idx % 128;
            if ((sublane_mask >> sublane) & 1) != 0 {
                grid_set_word(&mut tile.words, sublane, lane, u32::from_le_bytes(b4));
            }
        }
        tile
    }

    /// Packs this `[8, 128]` [`VregTile2D`] into a 4,096-byte little-endian buffer.
    #[must_use]
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(8 * 128 * 4);
        for (sublane_idx, sublane) in self.words.iter().enumerate() {
            let active = ((self.sublane_mask >> sublane_idx) & 1) != 0;
            for &w in sublane {
                let val = if active { w } else { 0 };
                out.extend_from_slice(&val.to_le_bytes());
            }
        }
        out
    }
}

/// Architectural `SMEM` / `.rodata` descriptor entry loaded alongside an `IMEM` VLIW bundle (`ImemAttributeEntry`).
#[derive(Debug, Clone)]
pub struct ImemAttributeEntry {
    /// Architectural instruction bundle and tensor dimension/window/sub-computation metadata.
    pub bundle: TpuInstructionBundle,
    /// Active [`ElementType`] for this instruction descriptor.
    pub elem_type: ElementType,
}

/// Architectural `TensorCore` VLIW execution state machine (`TpuCoreVmState`).
#[derive(Debug, Clone)]
pub struct TpuCoreVmState {
    /// 32 64-bit scalar general-purpose registers (`SREG[0..32]`).
    pub sreg: [u64; 32],
    /// 16 scalar predicate registers (`PREG[0..16]`).
    pub preg: [bool; 16],
    /// 64 vector register sublane words (`VREG[0..64]`).
    pub vreg_words: [u32; 64],
    /// Full architectural vector register tile bank (`VREG[0..255]`) storing physical tile payloads.
    pub vreg_tiles: BTreeMap<u8, Vec<u8>>,
    /// Physical 2D `[8, 128]` vector register tile file (`VREG_2D[0..64]`).
    pub vreg_2d_file: BTreeMap<u8, VregTile2D>,
    /// Architectural `SMEM` / `IMEM` constant and dimension descriptor table indexed by bundle `pc_offset`.
    pub imem_attr_table: BTreeMap<u32, ImemAttributeEntry>,
    /// Addressable on-chip `VMEM` scratchpad regions indexed by linear-scan `assigned_vmem_offset`.
    pub vmem_allocations: BTreeMap<u64, Vec<u8>>,
    /// Staged systolic `MXU` right-hand-side weight tile elements.
    pub mxu_weights: Vec<f64>,
    /// 8 sublane predicate flags (`VMASK[0..8]`).
    pub vmask: [bool; 8],
    /// Systolic matrix unit (`MXU`) accumulator tile summary (`[f32; 16]`).
    pub mxu_accum: [f32; 16],
    /// 256 architectural synchronization flag counters (`SYNC_FLAGS[0..256]`).
    pub sync_flags: [u32; 256],
    /// On-chip Scalar Memory (`SMEM`) scratchpad word bank (`[u64; 64]`).
    pub smem_words: [u64; 64],
    /// On-chip Vector Memory (`VMEM`) scratchpad word bank (`[u32; 256]`).
    pub vmem_words: [u32; 256],
    /// Current VLIW bundle program counter (`PC`).
    pub pc: u32,
    /// Total VLIW instruction bundles executed on this core.
    pub cycles_executed: u64,
}

impl Default for TpuCoreVmState {
    fn default() -> Self {
        Self::new()
    }
}

/// Deferred zero-clone in-place HBM mutation descriptor for an un-elided donated [`crate::compiler::TpuOpCode::SparseCoreEmbeddingUpdateFused`] bundle
///
/// (`PendingInPlaceSparseCoreMutation`).
#[derive(Debug, Clone)]
pub struct PendingInPlaceSparseCoreMutation {
    /// Zero-based program output index receiving the donated HBM buffer in place.
    pub donated_output_index: usize,
    /// Zero-based program parameter index whose HBM slab is donated in place.
    pub donated_input_param_index: usize,
    /// Fused `SparseCore` embedding update attribute (`table_rows`, `feature_width`, `scatter_overwrite`).
    pub attr: crate::compiler::opcode::SparseCoreEmbeddingUpdateAttr,
    /// Embedding table [`ElementType`].
    pub elem_type: ElementType,
    /// Validated scatter row indices in `0 .. attr.table_rows`.
    pub validated_ids: Vec<i64>,
    /// Evaluated `[validated_ids.len(), feature_width]` row delta bytes.
    pub step_bytes: Vec<u8>,
    /// Combiner reduction operation (`Sum`, `Max`, `Min`, `Product`).
    pub reduce_op: CollectiveReductionOp,
}

/// Demand-driven probed-row optimizer step plan pairing a probed [`crate::compiler::TpuOpCode::SparseCoreEmbeddingUpdateFused`] bundle (`sc_b_idx`) with its
///
/// single-consumer `FusedElementwise` step (`step_b_idx`) and optional single-consumer 2D `Gather`s.
#[derive(Debug, Clone)]
pub(super) struct ProbedSparseStepPlan {
    /// Bundle index of the consuming `SparseCoreEmbeddingUpdateFused` instruction.
    pub(super) sc_b_idx: usize,
    /// Bundle index of the deferred `FusedElementwise` optimizer step instruction.
    pub(super) step_b_idx: usize,
    /// `(step_operand_position, gather_bundle_index)` pairs for deferred 2D `F32` row `Gather`s.
    pub(super) deferred_gathers: Vec<(usize, usize)>,
    /// Embedding row feature width `D`.
    pub(super) width: usize,
}

impl TpuCoreVmState {
    /// Creates a zero-initialized [`TpuCoreVmState`].
    #[must_use]
    pub const fn new() -> Self {
        Self {
            sreg: [0; 32],
            preg: [true; 16],
            vreg_words: [0; 64],
            vreg_tiles: BTreeMap::new(),
            vreg_2d_file: BTreeMap::new(),
            imem_attr_table: BTreeMap::new(),
            vmem_allocations: BTreeMap::new(),
            mxu_weights: Vec::new(),
            vmask: [true; 8],
            mxu_accum: [0.0; 16],
            sync_flags: [0; 256],
            smem_words: [0; 64],
            vmem_words: [0; 256],
            pc: 0,
            cycles_executed: 0,
        }
    }

    /// Waits for `SYNC_FLAGS[sync_flag_id]` to reach at least `expected_value`, or returns
    /// [`LibTpuError::SyncFlagTimeout`].
    ///
    /// # Arguments
    ///
    /// * `device_id` - Logical device identifier for diagnostics.
    /// * `sync_flag_id` - Synchronization flag register index (`0..256`).
    /// * `expected_value` - Minimum threshold required for barrier completion.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::SyncFlagTimeout`] if the current counter is below `expected_value`.
    pub fn wait_sync_flag(
        &self,
        device_id: u32,
        sync_flag_id: u32,
        expected_value: u32,
    ) -> LibTpuResult<()> {
        let actual_value = val_at(&self.sync_flags, (sync_flag_id as usize) & 255, 0);
        if actual_value < expected_value {
            return Err(LibTpuError::SyncFlagTimeout {
                device_id,
                sync_flag_id,
                expected_value,
                actual_value,
            });
        }
        Ok(())
    }

    /// Inspects the architectural 2D `[8, 128]` (`8` sublanes $\times$ `128` lanes) `u32` register tile for vector register `vreg_index` (`VREG[0..32]`),
    ///
    /// unpacking any populated bytes from `self.vreg_tiles` or broadcasting `self.vreg_words[vreg_index & 63]` across sublane `0`.
    ///
    /// # Arguments
    ///
    /// * `vreg_index` - Architectural vector register index (`0..32`).
    #[must_use]
    pub fn inspect_vreg_2d_lanes(&self, vreg_index: u8) -> [[u32; 128]; 8] {
        if let Some(tile2d) = self.vreg_2d_file.get(&vreg_index) {
            return tile2d.words;
        }
        let mut grid = [[0_u32; 128]; 8];
        if let Some(tile_bytes) = self.vreg_tiles.get(&vreg_index) {
            for (word_idx, chunk) in tile_bytes.chunks_exact(4).take(8 * 128).enumerate() {
                let mut b4 = [0_u8; 4];
                b4.copy_from_slice(chunk);
                let sublane = word_idx / 128;
                let lane = word_idx % 128;
                grid_set_word(&mut grid, sublane, lane, u32::from_le_bytes(b4));
            }
        } else {
            let fallback = val_at(&self.vreg_words, usize::from(vreg_index) & 63, 0);
            grid[0][0] = fallback;
        }
        grid
    }

    /// Inspects the 16-element summary of matrix accumulator register `GMR[gmr_index]` (`0..4`).
    ///
    /// # Arguments
    ///
    /// * `gmr_index` - Matrix accumulator tile index (`0..4`).
    #[must_use]
    pub fn inspect_gmr_tile(&self, gmr_index: usize) -> [f32; 4] {
        let base = (gmr_index & 3) * 4;
        [
            val_at(&self.mxu_accum, base, 0.0),
            val_at(&self.mxu_accum, base + 1, 0.0),
            val_at(&self.mxu_accum, base + 2, 0.0),
            val_at(&self.mxu_accum, base + 3, 0.0),
        ]
    }

    /// Applies an architectural 2D `[8, 128]` cross-sublane / cross-lane permutation (`perm_mode`) on vector register `src_vreg` and stores the permuted 4,096-byte tile into
    ///
    /// `dst_vreg`.
    ///
    /// - `perm_mode == 0`: Identity copy (`8 x 128`).
    /// - `perm_mode == 1`: Sublane rotate-down by 1 (`sublane[s] <- sublane[(s + 7) & 7]`).
    /// - `perm_mode == 2`: Broadcast sublane `0` across all `8` sublanes.
    /// - `perm_mode == 3`: Transpose `8 x 8` sub-blocks within each `[8, 128]` tile.
    /// - `perm_mode >= 4`: Butterfly pairwise lane reduction across sublanes.
    ///
    /// # Arguments
    ///
    /// * `src_vreg` - Source physical vector register (`PhysicalVregId`).
    /// * `dst_vreg` - Destination physical vector register (`PhysicalVregId`).
    /// * `perm_mode` - Cross-lane permutation mode (`0..=4`).
    pub fn apply_vreg_2d_lane_permute(&mut self, src_vreg: u8, dst_vreg: u8, perm_mode: u8) {
        let src_grid = self.inspect_vreg_2d_lanes(src_vreg);
        let mut dst_grid = [[0_u32; 128]; 8];
        match perm_mode {
            0 => dst_grid = src_grid,
            1 => {
                for s in 0..8 {
                    grid_set_row(&mut dst_grid, s, grid_get_row(&src_grid, (s + 7) & 7));
                }
            }
            2 => {
                for dst_sublane in &mut dst_grid {
                    *dst_sublane = src_grid[0];
                }
            }
            3 => {
                for block in 0..16 {
                    let base_l = block * 8;
                    for r in 0..8 {
                        for c in 0..8 {
                            grid_set_word(
                                &mut dst_grid,
                                r,
                                base_l + c,
                                grid_get_word(&src_grid, c, base_l + r),
                            );
                        }
                    }
                }
            }
            _ => {
                for s in 0..8 {
                    let partner = s ^ 1;
                    for l in 0..128 {
                        let a = f32::from_bits(grid_get_word(&src_grid, s, l));
                        let b = f32::from_bits(grid_get_word(&src_grid, partner, l));
                        grid_set_word(&mut dst_grid, s, l, (a + b).to_bits());
                    }
                }
            }
        }
        let tile2d = VregTile2D {
            words: dst_grid,
            sublane_mask: 0xFF,
        };
        let packed = tile2d.to_bytes();
        set_val_at(
            &mut self.vreg_words,
            usize::from(dst_vreg) & 63,
            dst_grid[0][0],
        );
        self.vreg_2d_file.insert(dst_vreg, tile2d);
        self.vreg_tiles.insert(dst_vreg, packed);
    }

    /// Steps the `TensorCore` VLIW sequencer through a slice of [`crate::compiler::LloBundle`]s using a PC-driven fetch-decode-execute loop (`opcode == 5` unconditional jump,
    ///
    /// `opcode == 6` predicated branch on `PREG[dst_sreg]`, `opcode == 7` halt, `opcode == 8` `CALL` saving return PC in `SREG[31]`, `opcode == 9` `RET`), executing `S0`, `V0`, `M0`, `X0`, and `D0` slots in lockstep.
    ///
    /// # Arguments
    ///
    /// * `bundles` - Slice of architectural VLIW [`crate::compiler::LloBundle`]s.
    pub fn execute_vliw_stream(&mut self, bundles: &[crate::compiler::LloBundle]) {
        let num_bundles = bundles.len();
        let mut cur_idx = 0_usize;
        while let Some(bundle) = bundles.get(cur_idx) {
            self.pc = u32::try_from(cur_idx * 64).unwrap_or(0);
            self.step_vliw_bundle(bundle);
            let s0 = bundle.scalar_slot();
            let preg_idx = usize::from(s0.dst_sreg) & 15;
            if s0.opcode == 5 {
                let target_idx = ((s0.imm32 as usize) / 64).max(cur_idx + 1);
                cur_idx = target_idx.min(num_bundles);
                continue;
            } else if s0.opcode == 6 && val_at(&self.preg, preg_idx, false) {
                self.pc = s0.imm32;
                let target_idx = ((s0.imm32 as usize) / 64).max(cur_idx + 1);
                cur_idx = target_idx.min(num_bundles);
                continue;
            } else if s0.opcode == 7 {
                break;
            }
            cur_idx += 1;
        }
    }

    /// Decodes a generation-specific `IMEM` binary bitstream (`32B` `jfc`/`dfc`, `40B` `pfc`, `52B` `vfc`,
    ///
    /// or `64B` `gfc`/`iwc`) for `generation` and executes all decoded VLIW bundles on this [`TpuCoreVmState`].
    ///
    /// # Arguments
    ///
    /// * `generation` - Target Cloud TPU generation (`V2..=V7x`).
    /// * `bitstream` - Raw generation-specific `IMEM` bitstream produced by [`crate::compiler::LloBundle::encode_generation_bitstream`].
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if `bitstream` has a corrupted `HighwayHash64` tag or invalid bundle length.
    pub fn execute_generation_imem_bitstream(
        &mut self,
        generation: crate::types::TpuGeneration,
        bitstream: &[u8],
    ) -> LibTpuResult<usize> {
        let width = crate::compiler::LloBundle::generation_bundle_byte_width(generation);
        if bitstream.len() % width != 0 {
            return Err(LibTpuError::InvalidExecutableFormat {
                reason: format!(
                    "Invalid IMEM bitstream length {} for {:?} (bundle width {width})",
                    bitstream.len(),
                    generation
                ),
            });
        }
        let mut bundles = Vec::with_capacity(bitstream.len() / width);
        for chunk in bitstream.chunks_exact(width) {
            bundles.push(crate::compiler::LloBundle::decode_generation_bitstream(
                generation, chunk,
            )?);
        }
        let count = bundles.len();
        self.execute_vliw_stream(&bundles);
        Ok(count)
    }

    /// Steps a single architectural [`crate::compiler::LloBundle`] across
    /// `S0`, `V0`, `X0`, `M0`, and `D0` functional units.
    ///
    /// # Arguments
    ///
    /// * `bundle` - Architectural VLIW [`crate::compiler::LloBundle`] to execute.
    #[allow(clippy::too_many_lines)]
    pub fn step_vliw_bundle(&mut self, bundle: &crate::compiler::LloBundle) {
        record_host_vm_bundle_executions(1);
        let s0 = bundle.scalar_slot();
        let v0 = bundle.vector_slot();
        let m0 = bundle.matrix_slot();
        let x0 = bundle.xunary_slot();
        // S0: Scalar ALU & SMEM scratchpad update
        let s_dst = usize::from(s0.dst_sreg) & 31;
        let s_src0 = val_at(&self.sreg, usize::from(s0.src0_sreg) & 31, 0);
        let s_src1 = val_at(&self.sreg, usize::from(s0.src1_sreg) & 31, 0);
        let s_imm = u64::from(s0.imm32);
        let s_val = match s0.opcode {
            2 => s_src0.wrapping_sub(s_src1),
            3 => s_src0.wrapping_mul(s_src1.max(1)),
            4 => u64::from(s_src0 < s_src1.max(s_imm)),
            5 => s_imm,
            8 => u64::from(self.pc.saturating_add(64)),
            9 => self.sreg[31],
            _ => s_src0.wrapping_add(s_imm),
        };
        if s0.opcode == 8 {
            self.sreg[31] = s_val;
        }
        set_val_at(&mut self.sreg, s_dst, s_val);
        set_val_at(&mut self.smem_words, s_dst & 63, s_val);
        set_val_at(&mut self.preg, s_dst & 15, s_val != 0);

        let pre_step_attr = self.imem_attr_table.get(&self.pc).cloned().map(|entry| {
            let mut op_vecs: Vec<Vec<u8>> = Vec::with_capacity(entry.bundle.operand_slots.len());
            for &slot in &entry.bundle.operand_slots {
                #[allow(clippy::cast_possible_truncation)]
                let reg_key = (slot & 255) as u8;
                op_vecs.push(self.vreg_tiles.get(&reg_key).cloned().unwrap_or_default());
            }
            (entry, op_vecs)
        });

        // V0: Vector ALU & VMEM scratchpad update
        let v_dst = usize::try_from(v0.dst_vreg).unwrap_or(0) & 63;
        let v_src0 = val_at(
            &self.vreg_words,
            usize::try_from(v0.src0_vreg).unwrap_or(0) & 63,
            0,
        );
        let v_src1 = val_at(
            &self.vreg_words,
            usize::try_from(v0.src1_vreg).unwrap_or(0) & 63,
            0,
        );
        let v_op_decoded = u8::try_from(v0.opcode)
            .ok()
            .and_then(|b| crate::compiler::TpuOpCode::try_from(b).ok());
        let v_res = match v_op_decoded {
            Some(crate::compiler::TpuOpCode::AddF32) => {
                (f32::from_bits(v_src0) + f32::from_bits(v_src1)).to_bits()
            }
            Some(crate::compiler::TpuOpCode::SubF32) => {
                (f32::from_bits(v_src0) - f32::from_bits(v_src1)).to_bits()
            }
            Some(crate::compiler::TpuOpCode::MulF32) => {
                (f32::from_bits(v_src0) * f32::from_bits(v_src1)).to_bits()
            }
            Some(crate::compiler::TpuOpCode::DivF32) => {
                (f32::from_bits(v_src0) / f32::from_bits(v_src1)).to_bits()
            }
            Some(crate::compiler::TpuOpCode::MaxF32) => {
                f32::from_bits(v_src0).max(f32::from_bits(v_src1)).to_bits()
            }
            Some(crate::compiler::TpuOpCode::MinF32) => {
                f32::from_bits(v_src0).min(f32::from_bits(v_src1)).to_bits()
            }
            Some(crate::compiler::TpuOpCode::NegF32) => (-f32::from_bits(v_src0)).to_bits(),
            Some(crate::compiler::TpuOpCode::Abs) => f32::from_bits(v_src0).abs().to_bits(),
            _ => v_src0
                .wrapping_add(v_src1)
                .wrapping_add(u32::from(v0.opcode)),
        };
        set_val_at(&mut self.vreg_words, v_dst, v_res);
        set_val_at(&mut self.vmem_words, v_dst & 255, v_res);
        set_val_at(&mut self.vmask, v_dst & 7, (v0.lane_mask & 1) != 0);
        self.step_v0_tile(v0, v_op_decoded);

        // X0: Extended Unary / Transcendental Pipeline (EUP)
        if x0.opcode != 0 {
            let x_dst = usize::from(x0.dst_vreg) & 63;
            let x_src_bits = val_at(&self.vreg_words, usize::from(x0.src_vreg) & 63, 0);
            let x_src = f32::from_bits(x_src_bits);
            let x_op_decoded = crate::compiler::TpuOpCode::try_from(x0.opcode).ok();
            let x_res = match x_op_decoded {
                Some(crate::compiler::TpuOpCode::ExpF32) => x_src.exp().to_bits(),
                Some(crate::compiler::TpuOpCode::TanhF32) => x_src.tanh().to_bits(),
                Some(crate::compiler::TpuOpCode::Log) => x_src.ln().to_bits(),
                Some(crate::compiler::TpuOpCode::Sqrt) => x_src.sqrt().to_bits(),
                Some(crate::compiler::TpuOpCode::Rsqrt) => (1.0 / x_src.sqrt()).to_bits(),
                Some(crate::compiler::TpuOpCode::Sine) => x_src.sin().to_bits(),
                Some(crate::compiler::TpuOpCode::Cosine) => x_src.cos().to_bits(),
                _ => x_src_bits.wrapping_add(u32::from(x0.opcode)),
            };
            set_val_at(&mut self.vreg_words, x_dst, x_res);
            let elem_type =
                ElementType::from_raw(i32::from(v0.element_type)).unwrap_or(ElementType::F32);
            self.step_x0_tile(*x0, x_op_decoded, elem_type);
        }

        // M0: Systolic Matrix Multiply Unit (MXU)
        if m0.opcode != 0 {
            let m_idx = usize::from(m0.acc_vreg) & 15;
            let k_tiles = f32::from(m0.k_tiles.max(1));
            let next_mxu = val_at(&self.mxu_accum, m_idx, 0.0) + k_tiles;
            set_val_at(&mut self.mxu_accum, m_idx, next_mxu);
            let elem_type =
                ElementType::from_raw(i32::from(v0.element_type)).unwrap_or(ElementType::F32);
            self.step_m0_tile(m0, elem_type);
        }

        // Secondary Co-Issue Slots: S1, V1, and M1 (MXU1)
        let (s1_op, v1_op, m1_acc) = bundle.dual_issue_slots();
        if s1_op != 0 {
            let sec_scalar_idx = usize::from(s0.src1_sreg) & 31;
            let next_sreg = val_at(&self.sreg, sec_scalar_idx, 0).wrapping_add(u64::from(s1_op));
            set_val_at(&mut self.sreg, sec_scalar_idx, next_sreg);
        }
        if v1_op != 0 {
            let sec_vec_idx = usize::try_from(v0.src2_vreg).unwrap_or(0) & 63;
            let next_vw = val_at(&self.vreg_words, sec_vec_idx, 0).wrapping_add(u32::from(v1_op));
            set_val_at(&mut self.vreg_words, sec_vec_idx, next_vw);
        }
        if m1_acc != 0 {
            let sec_mxu_idx = usize::from(m1_acc) & 15;
            let next_sec_mxu = val_at(&self.mxu_accum, sec_mxu_idx, 0.0) + 1.0;
            set_val_at(&mut self.mxu_accum, sec_mxu_idx, next_sec_mxu);
        }

        // D0: Async DMA & SyncFlag completion barrier
        if bundle.dma_slot.dma_opcode != 0 {
            let space_off = u64::from(bundle.dma_slot.src_space) * 32;
            let sreg_off = u64::from(s0.imm32);
            let tile_opt = self
                .vmem_allocations
                .get(&space_off)
                .or_else(|| self.vmem_allocations.get(&sreg_off))
                .cloned();
            if let Some(tile) = tile_opt {
                #[allow(clippy::cast_possible_truncation)]
                let dst_reg = (v0.dst_vreg & 255) as u8;
                self.vreg_2d_file
                    .insert(dst_reg, VregTile2D::from_bytes(&tile, 0xFF));
                self.vreg_tiles.insert(dst_reg, tile);
            }
        }
        if let Some((attr_entry, op_vecs)) = pre_step_attr {
            let op_slices: Vec<&[u8]> = op_vecs.iter().map(Vec::as_slice).collect();
            let micro_out = SimulatedTpuHal::eval_bundle_with_attrs(
                &attr_entry.bundle,
                attr_entry.elem_type,
                &op_slices,
            );
            let word0 = u32::from_le(bytemuck::pod_read_unaligned::<u32>(
                micro_out.get(0..4).unwrap_or(&[0; 4]),
            ));
            let dst_slot = attr_entry.bundle.output_slot;
            set_val_at(&mut self.vreg_words, dst_slot & 63, word0);
            set_val_at(&mut self.vmem_words, dst_slot & 255, word0);
            #[allow(clippy::cast_possible_truncation)]
            let dst_key = (dst_slot & 255) as u8;
            self.vreg_2d_file
                .insert(dst_key, VregTile2D::from_bytes(&micro_out, v0.lane_mask));
            self.vreg_tiles.insert(dst_key, micro_out.clone());
            self.vmem_allocations
                .insert((dst_slot as u64) * 256, micro_out);
        }
        let sf_idx = usize::try_from(bundle.dma_slot.sync_flag_id).unwrap_or(0) & 255;
        let next_sf = val_at(&self.sync_flags, sf_idx, 0).wrapping_add(1);
        set_val_at(&mut self.sync_flags, sf_idx, next_sf);
        self.cycles_executed = self.cycles_executed.wrapping_add(1);
    }

    /// Applies the `V0` (`VectorAluSlot`) instruction across all elements of the physical tile in `vreg_tiles[src0_vreg]`, `vreg_tiles[src1_vreg]`,
    ///
    /// and `vreg_tiles[src2_vreg]` when populated, honoring `$vmr` (`vmask`) predication (`Select`, `Clamp`, `Compare*`), integer bitwise ops, and quantization (`UniformQuantize`, `UniformDequantize`, `BitcastConvert`).
    ///
    /// # Arguments
    ///
    /// * `vslot` - Architectural `VectorAluSlot` instruction fields.
    /// * `op_opt` - Decoded [`crate::compiler::TpuOpCode`], if valid.
    #[allow(
        clippy::too_many_lines,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss
    )]
    pub(super) fn step_v0_tile(
        &mut self,
        vslot: &crate::compiler::VectorAluSlot,
        op_opt: Option<crate::compiler::TpuOpCode>,
    ) {
        let s0_key = (vslot.src0_vreg & 255) as u8;
        let s1_key = (vslot.src1_vreg & 255) as u8;
        let s2_key = (vslot.src2_vreg & 255) as u8;
        let dst_key = (vslot.dst_vreg & 255) as u8;
        let elem_type =
            ElementType::from_raw(i32::from(vslot.element_type)).unwrap_or(ElementType::F32);
        let op = op_opt.unwrap_or(crate::compiler::TpuOpCode::AddF32);
        let empty: &[u8] = &[];
        let t0_bytes = self.vreg_tiles.get(&s0_key).map_or(empty, Vec::as_slice);
        let t1_bytes = self.vreg_tiles.get(&s1_key).map_or(t0_bytes, Vec::as_slice);
        let t2_bytes = self.vreg_tiles.get(&s2_key).map_or(t1_bytes, Vec::as_slice);
        if matches!(elem_type, ElementType::C64 | ElementType::C128) {
            let packed = SimulatedTpuHal::eval_binary_op(op, elem_type, t0_bytes, t1_bytes);
            self.vmem_allocations
                .insert(u64::from(dst_key) * 256, packed.clone());
            self.vreg_tiles.insert(dst_key, packed);
            return;
        }
        if matches!(
            op,
            crate::compiler::TpuOpCode::Cholesky
                | crate::compiler::TpuOpCode::TriangularSolve
                | crate::compiler::TpuOpCode::Fft
        ) {
            let packed = if op == crate::compiler::TpuOpCode::TriangularSolve {
                SimulatedTpuHal::eval_binary_op(op, elem_type, t0_bytes, t1_bytes)
            } else {
                SimulatedTpuHal::eval_unary_op(op, elem_type, t0_bytes)
            };
            self.vmem_allocations
                .insert(u64::from(dst_key) * 256, packed.clone());
            self.vreg_tiles.insert(dst_key, packed);
            return;
        }
        let v0 = elem_type.unpack_to_f64_vec(t0_bytes);
        let v1 = elem_type.unpack_to_f64_vec(t1_bytes);
        let v2 = elem_type.unpack_to_f64_vec(t2_bytes);
        if matches!(
            op,
            crate::compiler::TpuOpCode::ReduceSumF32
                | crate::compiler::TpuOpCode::ReduceMax
                | crate::compiler::TpuOpCode::ReduceMin
                | crate::compiler::TpuOpCode::Sort
                | crate::compiler::TpuOpCode::TopK
        ) {
            let reduced_vals = match op {
                crate::compiler::TpuOpCode::ReduceSumF32 => {
                    vec![v0.iter().copied().sum::<f64>(); v0.len().max(1)]
                }
                crate::compiler::TpuOpCode::ReduceMax => {
                    let m = v0.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                    vec![m; v0.len().max(1)]
                }
                crate::compiler::TpuOpCode::ReduceMin => {
                    let m = v0.iter().copied().fold(f64::INFINITY, f64::min);
                    vec![m; v0.len().max(1)]
                }
                crate::compiler::TpuOpCode::Sort => {
                    let mut sorted = v0;
                    sorted.sort_by(f64::total_cmp);
                    sorted
                }
                _ => {
                    let mut sorted = v0;
                    sorted.sort_by(f64::total_cmp);
                    sorted.reverse();
                    sorted
                }
            };
            let packed = elem_type.pack_from_f64_slice(&reduced_vals);
            self.vmem_allocations
                .insert(u64::from(dst_key) * 256, packed.clone());
            self.vreg_tiles.insert(dst_key, packed);
            return;
        }
        if matches!(elem_type, ElementType::S64 | ElementType::U64)
            || matches!(
                op,
                crate::compiler::TpuOpCode::And
                    | crate::compiler::TpuOpCode::Or
                    | crate::compiler::TpuOpCode::XorBytes
                    | crate::compiler::TpuOpCode::Not
                    | crate::compiler::TpuOpCode::ShiftLeft
                    | crate::compiler::TpuOpCode::ShiftRightLogical
                    | crate::compiler::TpuOpCode::ShiftRightArithmetic
                    | crate::compiler::TpuOpCode::PopulationCount
                    | crate::compiler::TpuOpCode::CountLeadingZeros
            )
        {
            let i0 = elem_type.unpack_to_i128_vec(t0_bytes);
            let i1 = elem_type.unpack_to_i128_vec(t1_bytes);
            let bit_width = u32::try_from(elem_type.bit_size().max(8)).unwrap_or(32);
            let mut out_ints = Vec::with_capacity(i0.len());
            for idx in 0..i0.len() {
                let a = i0.get(idx).copied().unwrap_or(0);
                let b = i1.get(idx).copied().unwrap_or(a);
                let shift_amt = u32::try_from(b.max(0)).unwrap_or(0) & (bit_width - 1);
                let res = match op {
                    crate::compiler::TpuOpCode::SubF32 => a.wrapping_sub(b),
                    crate::compiler::TpuOpCode::MulF32 => a.wrapping_mul(b),
                    crate::compiler::TpuOpCode::DivF32 => a.checked_div(b).unwrap_or(0),
                    crate::compiler::TpuOpCode::MaxF32 => a.max(b),
                    crate::compiler::TpuOpCode::MinF32 => a.min(b),
                    crate::compiler::TpuOpCode::NegF32 => a.wrapping_neg(),
                    crate::compiler::TpuOpCode::Abs => a.wrapping_abs(),
                    crate::compiler::TpuOpCode::And => a & b,
                    crate::compiler::TpuOpCode::Or => a | b,
                    crate::compiler::TpuOpCode::XorBytes => a ^ b,
                    crate::compiler::TpuOpCode::Not => !a,
                    crate::compiler::TpuOpCode::ShiftLeft => a.wrapping_shl(shift_amt),
                    crate::compiler::TpuOpCode::ShiftRightLogical => {
                        let mask = if bit_width >= 64 {
                            u128::from(u64::MAX)
                        } else {
                            (1_u128 << bit_width).wrapping_sub(1)
                        };
                        #[allow(clippy::cast_possible_wrap)]
                        let shifted = ((a as u128 & mask) >> shift_amt) as i128;
                        shifted
                    }
                    crate::compiler::TpuOpCode::ShiftRightArithmetic => a >> shift_amt,
                    crate::compiler::TpuOpCode::PopulationCount => {
                        let mask = if bit_width >= 64 {
                            u64::MAX
                        } else {
                            (1_u64 << bit_width).wrapping_sub(1)
                        };
                        i128::from(((a as u64) & mask).count_ones())
                    }
                    crate::compiler::TpuOpCode::CountLeadingZeros => {
                        if bit_width == 64 {
                            i128::from((a as u64).leading_zeros())
                        } else {
                            i128::from((a as u32).leading_zeros())
                        }
                    }
                    _ => a.wrapping_add(b),
                };
                out_ints.push(res);
            }
            let packed = elem_type.pack_from_i128_slice(&out_ints);
            self.vmem_allocations
                .insert(u64::from(dst_key) * 256, packed.clone());
            self.vreg_tiles.insert(dst_key, packed);
            return;
        }
        let len = v0.len();
        let mut out_vals = Vec::with_capacity(len);
        for idx in 0..len {
            let a = v0.get(idx).copied().unwrap_or(0.0);
            let b = v1.get(idx).copied().unwrap_or(a);
            let c = v2.get(idx).copied().unwrap_or(b);
            let mask_bit = (vslot.lane_mask & (1 << (idx & 7))) != 0;
            let val = match op {
                crate::compiler::TpuOpCode::SubF32 => a - b,
                crate::compiler::TpuOpCode::MulF32 => a * b,
                crate::compiler::TpuOpCode::DivF32 => a / b,
                crate::compiler::TpuOpCode::MaxF32 => a.max(b),
                crate::compiler::TpuOpCode::MinF32 => a.min(b),
                crate::compiler::TpuOpCode::NegF32 => -a,
                crate::compiler::TpuOpCode::Abs => a.abs(),
                crate::compiler::TpuOpCode::Identity
                | crate::compiler::TpuOpCode::BitcastConvert => a,
                crate::compiler::TpuOpCode::Select => {
                    if a != 0.0 && mask_bit {
                        b
                    } else {
                        c
                    }
                }
                crate::compiler::TpuOpCode::Clamp => b.clamp(a, c),
                crate::compiler::TpuOpCode::CompareEq => {
                    let eq = (a - b).abs() < 1e-9;
                    self.vmask.iter_mut().take(1).for_each(|m| *m = eq);
                    f64::from(u8::from(eq))
                }
                crate::compiler::TpuOpCode::CompareLt => {
                    let lt = a < b;
                    self.vmask.iter_mut().take(1).for_each(|m| *m = lt);
                    f64::from(u8::from(lt))
                }
                crate::compiler::TpuOpCode::CompareGt => {
                    let gt = a > b;
                    self.vmask.iter_mut().take(1).for_each(|m| *m = gt);
                    f64::from(u8::from(gt))
                }
                crate::compiler::TpuOpCode::UniformQuantize => {
                    (a * 127.0).round().clamp(-128.0, 127.0)
                }
                crate::compiler::TpuOpCode::UniformDequantize => a / 127.0,
                _ => a + b,
            };
            out_vals.push(val);
        }
        let packed = elem_type.pack_from_f64_slice(&out_vals);
        self.vmem_allocations
            .insert(u64::from(dst_key) * 256, packed.clone());
        self.vreg_tiles.insert(dst_key, packed);
    }

    /// Applies the `X0` (`ExtendedUnarySlot`) transcendental and cross-lane `XLU` permute instruction (`Transpose`, `BroadcastInDim`, `Reverse`, `Iota`, `Roll`, `Concatenate`,
    ///
    /// `Slice`, `Pad`, `Gather`, `Scatter`) across all elements of `vreg_tiles[src_vreg]` when populated.
    ///
    /// # Arguments
    ///
    /// * `xslot` - Architectural `ExtendedUnarySlot` instruction fields.
    /// * `op_opt` - Decoded [`crate::compiler::TpuOpCode`], if valid.
    /// * `elem_type` - Active [`ElementType`] for tile unpacking and packing.
    #[allow(
        clippy::too_many_lines,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss
    )]
    pub(super) fn step_x0_tile(
        &mut self,
        xslot: crate::compiler::ExtendedUnarySlot,
        op_opt: Option<crate::compiler::TpuOpCode>,
        elem_type: ElementType,
    ) {
        let src_key = (xslot.src_vreg & 255) as u8;
        let dst_key = (xslot.dst_vreg & 255) as u8;
        let op = op_opt.unwrap_or(crate::compiler::TpuOpCode::ExpF32);
        let empty: &[u8] = &[];
        let t_bytes = self.vreg_tiles.get(&src_key).map_or(empty, Vec::as_slice);
        let vals = elem_type.unpack_to_f64_vec(t_bytes);
        let out_vals: Vec<f64> = match op {
            crate::compiler::TpuOpCode::Transpose => {
                let rows = usize::from(xslot.perm_mode.max(1));
                let cols = vals.len().checked_div(rows).unwrap_or(1).max(1);
                let mut tr = vec![0.0_f64; vals.len()];
                for r in 0..rows {
                    for c in 0..cols {
                        for (&src_v, dst_v) in vals
                            .get(r * cols + c)
                            .into_iter()
                            .zip(tr.get_mut(c * rows + r))
                        {
                            *dst_v = src_v;
                        }
                    }
                }
                tr
            }
            crate::compiler::TpuOpCode::Reverse => vals.iter().copied().rev().collect(),
            crate::compiler::TpuOpCode::Iota => {
                let count = vals.len().max(usize::from(xslot.imm16).max(4));
                (0..count).map(|i| f64::from(i as u32)).collect()
            }
            crate::compiler::TpuOpCode::DynamicSlice => {
                let mut rolled = vals;
                let r_len = rolled.len();
                let shift = usize::from(xslot.imm16.max(1)) % r_len.max(1);
                rolled.rotate_right(shift.min(r_len));
                rolled
            }
            crate::compiler::TpuOpCode::BroadcastInDim => {
                let target_len = usize::from(xslot.imm16).max(vals.len()).max(1);
                let src_len = vals.len().max(1);
                (0..target_len)
                    .map(|i| vals.get(i % src_len).copied().unwrap_or(0.0))
                    .collect()
            }
            crate::compiler::TpuOpCode::Slice => {
                let start = usize::from(xslot.perm_mode).min(vals.len());
                let limit = usize::from(xslot.imm16.max(1)).min(vals.len()).max(start);
                vals.get(start..limit).unwrap_or_default().to_vec()
            }
            crate::compiler::TpuOpCode::Pad => {
                let pad_low = usize::from(xslot.perm_mode);
                let pad_high = usize::from(xslot.imm16);
                let mut padded = vec![0.0_f64; pad_low];
                padded.extend_from_slice(&vals);
                padded.resize(padded.len() + pad_high, 0.0);
                padded
            }
            crate::compiler::TpuOpCode::Concatenate => {
                let aux_key = (xslot.imm16 & 255) as u8;
                let aux_bytes = self.vreg_tiles.get(&aux_key).map_or(empty, Vec::as_slice);
                let mut cat = vals;
                cat.extend(elem_type.unpack_to_f64_vec(aux_bytes));
                cat
            }
            crate::compiler::TpuOpCode::Gather => {
                let idx_key = (xslot.imm16 & 255) as u8;
                let idx_bytes = self.vreg_tiles.get(&idx_key).map_or(t_bytes, Vec::as_slice);
                let indices = elem_type.unpack_to_f64_vec(idx_bytes);
                let n = vals.len().max(1);
                let mut sc_vm = SparseCoreVmState::new(0, n, 1, 0.0);
                sc_vm.table_weights = vals.iter().map(|&v| v as f32).collect();
                let row_ids: Vec<u32> = indices
                    .iter()
                    .map(|&idx_f| (idx_f.max(0.0) as u32) % (n as u32))
                    .collect();
                sc_vm
                    .sparse_gather(&row_ids)
                    .into_iter()
                    .map(f64::from)
                    .collect()
            }
            crate::compiler::TpuOpCode::Scatter => {
                let mut scattered = vals;
                let upd_key = (xslot.imm16 & 255) as u8;
                let upd_bytes = self.vreg_tiles.get(&upd_key).map_or(t_bytes, Vec::as_slice);
                let updates = elem_type.unpack_to_f64_vec(upd_bytes);
                let pos = usize::from(xslot.perm_mode);
                for (slot, &u) in scattered.iter_mut().skip(pos).zip(updates.iter()) {
                    *slot = u;
                }
                scattered
            }
            _ => vals
                .iter()
                .map(|&x| match op {
                    crate::compiler::TpuOpCode::TanhF32 => x.tanh(),
                    crate::compiler::TpuOpCode::Log => x.ln(),
                    crate::compiler::TpuOpCode::Sqrt => x.sqrt(),
                    crate::compiler::TpuOpCode::Rsqrt => 1.0 / x.sqrt(),
                    crate::compiler::TpuOpCode::Sine => x.sin(),
                    crate::compiler::TpuOpCode::Cosine => x.cos(),
                    _ => x.exp(),
                })
                .collect(),
        };
        let packed = elem_type.pack_from_f64_slice(&out_vals);
        self.vreg_tiles.insert(dst_key, packed);
    }

    /// Quantizes a single `f64` input operand according to `MatrixMxuSlot::precision_mode`
    /// before accumulating into `f32`/`f64` inside the systolic MXU array:
    ///
    /// - `0`: `BF16` round-to-nearest-even (`half::bf16::from_f64(x).to_f64()`)
    /// - `1`: `F32` IEEE-754 (`(x as f32) as f64`)
    /// - `2`: `INT8` / `S8` clamped signed 8-bit integer (`x.round().clamp(-128.0, 127.0)`)
    /// - `3`: `F8E4M3FN` / `F8E5M2` 8-bit float (`ElementType::F8E4M3Fn` round-trip)
    /// - `4`: `S4` / `U4` sub-byte 4-bit integer (`x.round().clamp(-8.0, 7.0)`)
    ///
    /// # Arguments
    ///
    /// * `val` - Raw `f64` matrix operand value.
    /// * `precision_mode` - `MatrixMxuSlot::precision_mode` code (`0..=4`).
    #[must_use]
    #[allow(clippy::cast_possible_truncation)]
    pub(super) fn quantize_mxu_operand(val: f64, precision_mode: u8) -> f64 {
        match crate::types::MxuPrecisionMode::from_raw(precision_mode) {
            crate::types::MxuPrecisionMode::Bf16 => half::bf16::from_f64(val).to_f64(),
            crate::types::MxuPrecisionMode::Int8 => val.round().clamp(-128.0, 127.0),
            crate::types::MxuPrecisionMode::Fp8E4M3Fn => {
                let raw = ElementType::F8E4M3Fn.pack_from_f64_slice(&[val]);
                ElementType::F8E4M3Fn
                    .unpack_to_f64_vec(&raw)
                    .first()
                    .copied()
                    .unwrap_or(val)
            }
            crate::types::MxuPrecisionMode::Fp8E5M2 => {
                let raw = ElementType::F8E5M2.pack_from_f64_slice(&[val]);
                ElementType::F8E5M2
                    .unpack_to_f64_vec(&raw)
                    .first()
                    .copied()
                    .unwrap_or(val)
            }
            crate::types::MxuPrecisionMode::Int4 => val.round().clamp(-8.0, 7.0),
            crate::types::MxuPrecisionMode::Fp4E2M1Fn => {
                let raw = ElementType::F4E2M1Fn.pack_from_f64_slice(&[val]);
                ElementType::F4E2M1Fn
                    .unpack_to_f64_vec(&raw)
                    .first()
                    .copied()
                    .unwrap_or(val)
            }
            crate::types::MxuPrecisionMode::F32 => f64::from(val as f32),
        }
    }

    /// Applies the `M0` (`MatrixMxuSlot`) systolic contraction across `vreg_tiles[lhs_vreg]` and
    /// `mxu_weights` (or `vreg_tiles[rhs_vreg]`) into `vreg_tiles[acc_vreg]`.
    ///
    /// Supports arbitrary rectangular and batched contractions `[B, M, K] x [B, K, N] -> [B, M, N]`
    /// encoded in `mslot.flags` (`(M << 8) | N`) and `mslot.k_tiles` (`(B << 8) | K`), as well as
    /// automatic square `[N, N] x [N, N]` inference when `flags <= 1`, and honors `mslot.precision_mode`
    /// (`BF16`, `F32`, `INT8`, `FP8`, `S4`).
    ///
    /// # Arguments
    ///
    /// * `mslot` - Architectural `MatrixMxuSlot` instruction fields.
    /// * `elem_type` - Active [`ElementType`] for tile unpacking and packing.
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    pub(super) fn step_m0_tile(
        &mut self,
        mslot: &crate::compiler::MatrixMxuSlot,
        elem_type: ElementType,
    ) {
        let lhs_key = (mslot.lhs_vreg & 255) as u8;
        let rhs_key = (mslot.rhs_vreg & 255) as u8;
        let acc_key = (mslot.acc_vreg & 255) as u8;
        let empty: &[u8] = &[];
        let lhs_bytes = self.vreg_tiles.get(&lhs_key).map_or(empty, Vec::as_slice);
        let lhs_vals = elem_type.unpack_to_f64_vec(lhs_bytes);
        let rhs_vals = if self.mxu_weights.is_empty() {
            let rhs_bytes = self
                .vreg_tiles
                .get(&rhs_key)
                .map_or(lhs_bytes, Vec::as_slice);
            elem_type.unpack_to_f64_vec(rhs_bytes)
        } else {
            self.mxu_weights.clone()
        };

        let sq = lhs_vals.len().isqrt().max(1);
        let m_dim = usize::from(mslot.flags >> 8).max(sq);
        let n_dim = usize::from((mslot.flags & 0xFF) & !1).max(m_dim);
        let batch = usize::from(mslot.k_tiles >> 8).max(1);
        let k_dim = usize::from((mslot.k_tiles & 0xFF) & !1).max(m_dim);

        let mut out_vals = Vec::with_capacity(batch * m_dim * n_dim);
        for b in 0..batch {
            let lhs_b_off = b * m_dim * k_dim;
            let rhs_b_off = b * k_dim * n_dim;
            for r in 0..m_dim {
                for c in 0..n_dim {
                    let mut acc = 0.0_f32;
                    for k in 0..k_dim {
                        let raw_l = lhs_vals
                            .get(lhs_b_off + r * k_dim + k)
                            .copied()
                            .unwrap_or(0.0);
                        let raw_r = rhs_vals
                            .get(rhs_b_off + k * n_dim + c)
                            .copied()
                            .unwrap_or(0.0);
                        let ql = Self::quantize_mxu_operand(raw_l, mslot.precision_mode) as f32;
                        let qr = Self::quantize_mxu_operand(raw_r, mslot.precision_mode) as f32;
                        acc = ql.mul_add(qr, acc);
                    }
                    out_vals.push(f64::from(acc));
                }
            }
        }
        let packed = elem_type.pack_from_f64_slice(&out_vals);
        self.vreg_tiles.insert(acc_key, packed);
    }

    /// Decodes a binary `IMEM` image of 64-byte [`crate::compiler::LloBundle`] words and steps
    /// the [`TpuCoreVmState`] VLIW execution engine through every bundle.
    ///
    /// # Arguments
    ///
    /// * `imem_bytes` - Raw `IMEM` binary image produced by [`CompiledProgram::encode_architectural_imem`].
    pub fn execute_imem_bytes(&mut self, imem_bytes: &[u8]) {
        let bundles = CompiledProgram::decode_architectural_imem(imem_bytes);
        self.execute_vliw_stream(&bundles);
    }
}
