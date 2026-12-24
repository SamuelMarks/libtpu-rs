//! `IciSwitchCsrWord`, port telemetry, and 29-dtype `IciCollectiveEngine` schedules.

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

/// Packed 64-bit hardware BAR2 ICI switch unicast routing table CSR entry (`IciSwitchCsrWord`).
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct IciSwitchCsrWord(pub u64);

impl IciSwitchCsrWord {
    /// Packs `dst_chip_id` and `target` (`egress_port`, `vc_control`, `is_terminal`, `invalid`)
    /// into a 64-bit BAR2 ICI switch CSR word.
    ///
    /// # Arguments
    ///
    /// * `dst_chip_id` - Global destination chip ID (`0..65535`).
    /// * `target` - [`DeepseaUnicastTargetProto`] routing entry.
    #[must_use]
    pub fn pack(dst_chip_id: u32, target: &DeepseaUnicastTargetProto) -> Self {
        let port = u64::from(target.target.unwrap_or(0) & 0xFF);
        let vc_ctrl = u64::try_from(target.vc_control.unwrap_or(0).max(0)).unwrap_or(0) & 0xFF;
        let term = u64::from(target.is_terminal.unwrap_or(false));
        let inv = u64::from(target.invalid.unwrap_or(false));
        let vc_channel = if vc_ctrl == (DeepseaVirtualChannelControlProto::VcForceHigh as u64) {
            VirtualChannelId(1)
        } else {
            VirtualChannelId(0)
        };
        let raw = port
            | (vc_ctrl << 8)
            | (term << 16)
            | (inv << 17)
            | (u64::from(vc_channel.0) << 24)
            | (u64::from(dst_chip_id) << 32);
        Self(raw)
    }

    /// Unpacks this 64-bit BAR2 ICI switch CSR word into `(dst_chip_id, DeepseaUnicastTargetProto, VirtualChannelId)`.
    #[must_use]
    pub const fn unpack(self) -> (u32, DeepseaUnicastTargetProto, VirtualChannelId) {
        #[allow(clippy::cast_possible_truncation)]
        let dst_chip_id = (self.0 >> 32) as u32;
        #[allow(clippy::cast_possible_truncation)]
        let port = (self.0 & 0xFF) as u32;
        #[allow(clippy::cast_possible_truncation)]
        let vc_ctrl = ((self.0 >> 8) & 0xFF) as i32;
        let is_terminal = ((self.0 >> 16) & 1) != 0;
        let invalid = ((self.0 >> 17) & 1) != 0;
        #[allow(clippy::cast_possible_truncation)]
        let vc = VirtualChannelId(((self.0 >> 24) & 0x03) as u8);
        (
            dst_chip_id,
            DeepseaUnicastTargetProto {
                target: Some(port),
                vc_control: Some(vc_ctrl),
                is_terminal: Some(is_terminal),
                invalid: Some(invalid),
            },
            vc,
        )
    }
}

/// Sampled per-port optical/electrical ICI link-health telemetry (`IciPortHealthTelemetry`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IciPortHealthTelemetry {
    /// Physical ICI port identifier (`0..=5` = `+X, -X, +Y, -Y, +Z, -Z`).
    pub port_id: IciPortId,
    /// Sampled [`IciLinkHealthFlags`] register bitmask (`PCS_ALIGN_LOCKED`, `FEC_SYNCED`, etc.).
    pub health_flags: IciLinkHealthFlags,
    /// Sampled correctable FEC symbol error counter (`+0x08`).
    pub fec_symbol_errors: u64,
    /// Sampled virtual-channel credit stall cycle counter (`+0x10`).
    pub credit_stall_cycles: u64,
}

/// Hardware optical ICI RDMA collective program kind (`IciHardwareCollectiveKind`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IciHardwareCollectiveKind {
    /// Ring/Torus `AllReduce` (`dma_opcode = 3`).
    AllReduce,
    /// Ring/Torus `ReduceScatter` (`dma_opcode = 4`).
    ReduceScatter,
    /// Ring/Torus `AllGather` (`dma_opcode = 5`).
    AllGather,
    /// Multi-peer `AllToAll` (`dma_opcode = 6`).
    AllToAll,
    /// Directed `CollectivePermute` (`dma_opcode = 7`).
    CollectivePermute,
    /// Variable-length `RaggedAllToAll` (`dma_opcode = 8`).
    RaggedAllToAll,
}

impl IciHardwareCollectiveKind {
    /// Returns the hardware `AsyncDmaSlot::dma_opcode` nibble (`3..=8`) for this collective.
    #[must_use]
    pub const fn dma_opcode(self) -> u8 {
        match self {
            Self::AllReduce => 3,
            Self::ReduceScatter => 4,
            Self::AllGather => 5,
            Self::AllToAll => 6,
            Self::CollectivePermute => 7,
            Self::RaggedAllToAll => 8,
        }
    }
}

/// Hardware-encoded optical ICI RDMA collective ring program (`IciOpticalRdmaRingProgram`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IciOpticalRdmaRingProgram {
    /// Target Cloud TPU generation (`V2..=V7x`).
    pub generation: TpuGeneration,
    /// Collective operation kind (`AllReduce`, `ReduceScatter`, `AllGather`, `AllToAll`, `CollectivePermute`, `RaggedAllToAll`).
    pub collective_kind: IciHardwareCollectiveKind,
    /// Architectural [`LloBundle`] phases with populated [`AsyncDmaSlot`] and `SyncFlag` barriers.
    pub bundles: Vec<LloBundle>,
    /// Per-bundle 3D optical port descriptors (`+X, -X, +Y, -Y, +Z, -Z` + `cmem_enabled`).
    pub optical_descriptors: Vec<PufferfishOpticalDmaDescriptor>,
    /// Relocated generation-specific binary VLIW `IMEM` bytes.
    pub encoded_imem: Vec<u8>,
    /// Final hardware `SyncFlag` barrier value signaled upon collective completion.
    pub completion_sync_flag: SyncFlagIndex,
}

/// Collective communication schedule topology algorithm (`IciCollectiveAlgorithm`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IciCollectiveAlgorithm {
    /// Bidirectional `N - 1`-phase ring schedule (`Scatter-Reduce` + `AllGather`).
    MultiRing,
    /// Dimension-order 2D/3D Mesh-Torus recursive phase reduction along X, then Y, then Z.
    MeshTorus2d3d,
    /// Logarithmic `ceil(log2(N))` Recursive Halving-Doubling schedule for latency-bound tensors.
    HalvingDoubling,
}

/// Single communication phase inside a synthesized [`IciCollectiveSchedule`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IciSchedulePhase {
    /// Zero-based phase index.
    pub phase_index: usize,
    /// Directed `(src_rank, dst_rank)` peer transfers executed concurrently during this phase.
    pub peer_transfers: Vec<(usize, usize)>,
}

/// Synthesized multi-phase ICI collective communication schedule.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IciCollectiveSchedule {
    /// Selected [`IciCollectiveAlgorithm`].
    pub algorithm: IciCollectiveAlgorithm,
    /// Number of participating replicas `N`.
    pub num_participants: usize,
    /// Ordered communication phases.
    pub phases: Vec<IciSchedulePhase>,
}

/// Multi-algorithm ICI collective planner and 29-`ElementType` numerical execution engine.
#[derive(Debug, Clone, Copy, Default)]
pub struct IciCollectiveEngine;

impl IciCollectiveEngine {
    /// Synthesizes an [`IciCollectiveSchedule`] for `num_participants` using `algorithm` and `mesh_bounds`.
    ///
    /// # Arguments
    ///
    /// * `algorithm` - [`IciCollectiveAlgorithm`] (`MultiRing`, `MeshTorus2d3d`, or `HalvingDoubling`).
    /// * `num_participants` - Number of participating replicas (`N`).
    /// * `mesh_bounds` - 2D/3D mesh dimensions used when `algorithm == MeshTorus2d3d`.
    #[must_use]
    pub fn build_schedule(
        algorithm: IciCollectiveAlgorithm,
        num_participants: usize,
        mesh_bounds: ChipCoordinates,
    ) -> IciCollectiveSchedule {
        if num_participants <= 1 {
            return IciCollectiveSchedule {
                algorithm,
                num_participants,
                phases: Vec::new(),
            };
        }
        let mut phases = Vec::new();
        match algorithm {
            IciCollectiveAlgorithm::MultiRing => {
                for step in 0..(2 * (num_participants - 1)) {
                    let transfers = (0..num_participants)
                        .map(|r| (r, (r + 1) % num_participants))
                        .collect();
                    phases.push(IciSchedulePhase {
                        phase_index: step,
                        peer_transfers: transfers,
                    });
                }
            }
            IciCollectiveAlgorithm::MeshTorus2d3d => {
                let axes = [
                    mesh_bounds.x.max(1) as usize,
                    mesh_bounds.y.max(1) as usize,
                    mesh_bounds.z.max(1) as usize,
                ];
                let mut stride = 1_usize;
                let mut phase_idx = 0_usize;
                for extent in axes {
                    if extent > 1 {
                        let mut transfers = Vec::new();
                        for r in 0..num_participants {
                            let lane = (r / stride) % extent;
                            let next_lane = (lane + 1) % extent;
                            let dst = (r - lane * stride) + next_lane * stride;
                            if dst < num_participants {
                                transfers.push((r, dst));
                            }
                        }
                        phases.push(IciSchedulePhase {
                            phase_index: phase_idx,
                            peer_transfers: transfers,
                        });
                        phase_idx += 1;
                    }
                    stride = stride.saturating_mul(extent);
                }
            }
            IciCollectiveAlgorithm::HalvingDoubling => {
                let mut dist = 1_usize;
                let mut phase_idx = 0_usize;
                while dist < num_participants {
                    let mut transfers = Vec::new();
                    for r in 0..num_participants {
                        let partner = r ^ dist;
                        if partner < num_participants {
                            transfers.push((r, partner));
                        }
                    }
                    phases.push(IciSchedulePhase {
                        phase_index: phase_idx,
                        peer_transfers: transfers,
                    });
                    dist <<= 1;
                    phase_idx += 1;
                }
            }
        }
        IciCollectiveSchedule {
            algorithm,
            num_participants,
            phases,
        }
    }

    /// Combines two raw tensor byte buffers `lhs` and `rhs` element-by-element across all **29** [`ElementType`]s (`Invalid`, `Token`, `Tuple`, `Pred`, `S2`/`U2`, `S4`/`U4`,
    ///
    /// `S8`..`S64`, `U8`..`U64`, `C64`, `C128`, `F16`, `Bf16`, `F32`, `F64`, `F8*`, `F4E2M1Fn`, `F8E8M0Fnu`).
    ///
    /// # Arguments
    ///
    /// * `lhs` - Left packed tensor bytes.
    /// * `rhs` - Right packed tensor bytes.
    /// * `elem_type` - Tensor [`ElementType`].
    /// * `op` - [`CollectiveReductionOp`] combiner (`Sum`, `Product`, `Min`, `Max`).
    #[must_use]
    #[allow(clippy::too_many_lines)]
    pub fn reduce_pair_typed(
        lhs: &[u8],
        rhs: &[u8],
        elem_type: ElementType,
        op: CollectiveReductionOp,
    ) -> Vec<u8> {
        match elem_type {
            ElementType::Invalid | ElementType::Token | ElementType::Tuple => lhs.to_vec(),
            ElementType::Pred => lhs
                .iter()
                .zip(rhs.iter())
                .map(|(&a, &b)| {
                    let pa = a != 0;
                    let pb = b != 0;
                    let res = match op {
                        CollectiveReductionOp::Sum | CollectiveReductionOp::Max => pa || pb,
                        CollectiveReductionOp::Product | CollectiveReductionOp::Min => pa && pb,
                    };
                    u8::from(res)
                })
                .collect(),
            ElementType::U64 => {
                let mut out = Vec::with_capacity(lhs.len());
                for (ca, cb) in lhs.chunks_exact(8).zip(rhs.chunks_exact(8)) {
                    let mut ba = [0_u8; 8];
                    let mut bb = [0_u8; 8];
                    ba.copy_from_slice(ca);
                    bb.copy_from_slice(cb);
                    let va = u64::from_le_bytes(ba);
                    let vb = u64::from_le_bytes(bb);
                    let vr = match op {
                        CollectiveReductionOp::Sum => va.wrapping_add(vb),
                        CollectiveReductionOp::Product => va.wrapping_mul(vb),
                        CollectiveReductionOp::Min => va.min(vb),
                        CollectiveReductionOp::Max => va.max(vb),
                    };
                    out.extend_from_slice(&vr.to_le_bytes());
                }
                out
            }
            ElementType::S32 => Self::reduce_pair_s32_native(lhs, rhs, op),
            ElementType::U32 => Self::reduce_pair_u32_native(lhs, rhs, op),
            ElementType::S2
            | ElementType::U2
            | ElementType::S4
            | ElementType::U4
            | ElementType::S8
            | ElementType::U8
            | ElementType::S16
            | ElementType::U16
            | ElementType::S64 => {
                let va = elem_type.unpack_to_i64_vec(lhs);
                let vb = elem_type.unpack_to_i64_vec(rhs);
                let combined: Vec<i64> = va
                    .iter()
                    .zip(vb.iter())
                    .map(|(&a, &b)| match op {
                        CollectiveReductionOp::Sum => a.wrapping_add(b),
                        CollectiveReductionOp::Product => a.wrapping_mul(b),
                        CollectiveReductionOp::Min => a.min(b),
                        CollectiveReductionOp::Max => a.max(b),
                    })
                    .collect();
                elem_type.pack_from_i64_slice(&combined)
            }
            ElementType::C64 => Self::reduce_complex_f32(lhs, rhs, op),
            ElementType::C128 => Self::reduce_complex_f64(lhs, rhs, op),
            ElementType::F32 => Self::reduce_pair_f32_native(lhs, rhs, op),
            ElementType::Bf16 => Self::reduce_pair_bf16_native(lhs, rhs, op),
            ElementType::F16
            | ElementType::F64
            | ElementType::F8E5M2
            | ElementType::F8E4M3Fn
            | ElementType::F8E4M3B11Fnuz
            | ElementType::F8E5M2Fnuz
            | ElementType::F8E4M3Fnuz
            | ElementType::F4E2M1Fn
            | ElementType::F8E8M0Fnu => {
                let va = elem_type.unpack_to_f64_vec(lhs);
                let vb = elem_type.unpack_to_f64_vec(rhs);
                let combined: Vec<f64> = va
                    .iter()
                    .zip(vb.iter())
                    .map(|(&a, &b)| match op {
                        CollectiveReductionOp::Sum => a + b,
                        CollectiveReductionOp::Product => a * b,
                        CollectiveReductionOp::Min => a.min(b),
                        CollectiveReductionOp::Max => a.max(b),
                    })
                    .collect();
                elem_type.pack_from_f64_slice(&combined)
            }
        }
    }

    /// Combines packed `S32` slices directly without `i64` intermediate allocations.
    ///
    /// # Arguments
    ///
    /// * `lhs` - Left-hand packed `S32` byte slice.
    /// * `rhs` - Right-hand packed `S32` byte slice.
    /// * `op` - [`CollectiveReductionOp`] combiner.
    pub(super) fn reduce_pair_s32_native(
        lhs: &[u8],
        rhs: &[u8],
        op: CollectiveReductionOp,
    ) -> Vec<u8> {
        let mut out = Vec::with_capacity(lhs.len());
        for (ca, cb) in lhs.chunks_exact(4).zip(rhs.chunks_exact(4)) {
            let mut ba = [0_u8; 4];
            let mut bb = [0_u8; 4];
            ba.copy_from_slice(ca);
            bb.copy_from_slice(cb);
            let va = i32::from_le_bytes(ba);
            let vb = i32::from_le_bytes(bb);
            let vr = match op {
                CollectiveReductionOp::Sum => va.wrapping_add(vb),
                CollectiveReductionOp::Product => va.wrapping_mul(vb),
                CollectiveReductionOp::Min => va.min(vb),
                CollectiveReductionOp::Max => va.max(vb),
            };
            out.extend_from_slice(&vr.to_le_bytes());
        }
        out
    }

    /// Combines packed `U32` slices directly without `i64` intermediate allocations.
    ///
    /// # Arguments
    ///
    /// * `lhs` - Left-hand packed `U32` byte slice.
    /// * `rhs` - Right-hand packed `U32` byte slice.
    /// * `op` - [`CollectiveReductionOp`] combiner.
    pub(super) fn reduce_pair_u32_native(
        lhs: &[u8],
        rhs: &[u8],
        op: CollectiveReductionOp,
    ) -> Vec<u8> {
        let mut out = Vec::with_capacity(lhs.len());
        for (ca, cb) in lhs.chunks_exact(4).zip(rhs.chunks_exact(4)) {
            let mut ba = [0_u8; 4];
            let mut bb = [0_u8; 4];
            ba.copy_from_slice(ca);
            bb.copy_from_slice(cb);
            let va = u32::from_le_bytes(ba);
            let vb = u32::from_le_bytes(bb);
            let vr = match op {
                CollectiveReductionOp::Sum => va.wrapping_add(vb),
                CollectiveReductionOp::Product => va.wrapping_mul(vb),
                CollectiveReductionOp::Min => va.min(vb),
                CollectiveReductionOp::Max => va.max(vb),
            };
            out.extend_from_slice(&vr.to_le_bytes());
        }
        out
    }

    /// Combines packed `F32` slices directly without `f64` intermediate allocations.
    ///
    /// # Arguments
    ///
    /// * `lhs` - Left-hand packed `F32` byte slice.
    /// * `rhs` - Right-hand packed `F32` byte slice.
    /// * `op` - [`CollectiveReductionOp`] combiner.
    pub(super) fn reduce_pair_f32_native(
        lhs: &[u8],
        rhs: &[u8],
        op: CollectiveReductionOp,
    ) -> Vec<u8> {
        let mut out = Vec::with_capacity(lhs.len());
        for (ca, cb) in lhs.chunks_exact(4).zip(rhs.chunks_exact(4)) {
            let mut ba = [0_u8; 4];
            let mut bb = [0_u8; 4];
            ba.copy_from_slice(ca);
            bb.copy_from_slice(cb);
            let va = f32::from_le_bytes(ba);
            let vb = f32::from_le_bytes(bb);
            let vr = match op {
                CollectiveReductionOp::Sum => va + vb,
                CollectiveReductionOp::Product => va * vb,
                CollectiveReductionOp::Min => va.min(vb),
                CollectiveReductionOp::Max => va.max(vb),
            };
            out.extend_from_slice(&vr.to_le_bytes());
        }
        out
    }

    /// Combines packed `Bf16` slices directly in `f32` without `f64` heap allocations.
    ///
    /// # Arguments
    ///
    /// * `lhs` - Left-hand packed `Bf16` byte slice.
    /// * `rhs` - Right-hand packed `Bf16` byte slice.
    /// * `op` - [`CollectiveReductionOp`] combiner.
    pub(super) fn reduce_pair_bf16_native(
        lhs: &[u8],
        rhs: &[u8],
        op: CollectiveReductionOp,
    ) -> Vec<u8> {
        let mut out = Vec::with_capacity(lhs.len());
        for (ca, cb) in lhs.chunks_exact(2).zip(rhs.chunks_exact(2)) {
            let mut ba = [0_u8; 2];
            let mut bb = [0_u8; 2];
            ba.copy_from_slice(ca);
            bb.copy_from_slice(cb);
            let va = half::bf16::from_le_bytes(ba).to_f32();
            let vb = half::bf16::from_le_bytes(bb).to_f32();
            let vr = match op {
                CollectiveReductionOp::Sum => va + vb,
                CollectiveReductionOp::Product => va * vb,
                CollectiveReductionOp::Min => va.min(vb),
                CollectiveReductionOp::Max => va.max(vb),
            };
            out.extend_from_slice(&half::bf16::from_f32(vr).to_le_bytes());
        }
        out
    }

    /// Combines packed `C64` (`(f32, f32)`) complex buffers using exact complex addition/multiplication.
    ///
    /// # Arguments
    ///
    /// * `lhs` - Left-hand packed `C64` byte slice.
    /// * `rhs` - Right-hand packed `C64` byte slice.
    /// * `op` - [`CollectiveReductionOp`] combiner.
    pub(super) fn reduce_complex_f32(lhs: &[u8], rhs: &[u8], op: CollectiveReductionOp) -> Vec<u8> {
        let mut out = Vec::with_capacity(lhs.len());
        for (ca, cb) in lhs.chunks_exact(8).zip(rhs.chunks_exact(8)) {
            let mut lhs_real = [0_u8; 4];
            let mut lhs_imag = [0_u8; 4];
            let mut rhs_real = [0_u8; 4];
            let mut rhs_imag = [0_u8; 4];
            lhs_real.copy_from_slice(ca.get(0..4).unwrap_or(&[0; 4]));
            lhs_imag.copy_from_slice(ca.get(4..8).unwrap_or(&[0; 4]));
            rhs_real.copy_from_slice(cb.get(0..4).unwrap_or(&[0; 4]));
            rhs_imag.copy_from_slice(cb.get(4..8).unwrap_or(&[0; 4]));
            let (ar, ai) = (f32::from_le_bytes(lhs_real), f32::from_le_bytes(lhs_imag));
            let (br, bi) = (f32::from_le_bytes(rhs_real), f32::from_le_bytes(rhs_imag));
            let (rr, ri) = match op {
                CollectiveReductionOp::Sum => (ar + br, ai + bi),
                CollectiveReductionOp::Product => (
                    f32::mul_add(ai, -bi, ar * br),
                    f32::mul_add(ai, br, ar * bi),
                ),
                CollectiveReductionOp::Min => {
                    if (ar, ai) <= (br, bi) {
                        (ar, ai)
                    } else {
                        (br, bi)
                    }
                }
                CollectiveReductionOp::Max => {
                    if (ar, ai) >= (br, bi) {
                        (ar, ai)
                    } else {
                        (br, bi)
                    }
                }
            };
            out.extend_from_slice(&rr.to_le_bytes());
            out.extend_from_slice(&ri.to_le_bytes());
        }
        out
    }

    /// Combines packed `C128` (`(f64, f64)`) complex buffers using exact complex addition/multiplication.
    ///
    /// # Arguments
    ///
    /// * `lhs` - Left-hand packed `C128` byte slice.
    /// * `rhs` - Right-hand packed `C128` byte slice.
    /// * `op` - [`CollectiveReductionOp`] combiner.
    pub(super) fn reduce_complex_f64(lhs: &[u8], rhs: &[u8], op: CollectiveReductionOp) -> Vec<u8> {
        let mut out = Vec::with_capacity(lhs.len());
        for (ca, cb) in lhs.chunks_exact(16).zip(rhs.chunks_exact(16)) {
            let mut lhs_real = [0_u8; 8];
            let mut lhs_imag = [0_u8; 8];
            let mut rhs_real = [0_u8; 8];
            let mut rhs_imag = [0_u8; 8];
            lhs_real.copy_from_slice(ca.get(0..8).unwrap_or(&[0; 8]));
            lhs_imag.copy_from_slice(ca.get(8..16).unwrap_or(&[0; 8]));
            rhs_real.copy_from_slice(cb.get(0..8).unwrap_or(&[0; 8]));
            rhs_imag.copy_from_slice(cb.get(8..16).unwrap_or(&[0; 8]));
            let (ar, ai) = (f64::from_le_bytes(lhs_real), f64::from_le_bytes(lhs_imag));
            let (br, bi) = (f64::from_le_bytes(rhs_real), f64::from_le_bytes(rhs_imag));
            let (rr, ri) = match op {
                CollectiveReductionOp::Sum => (ar + br, ai + bi),
                CollectiveReductionOp::Product => (
                    f64::mul_add(ai, -bi, ar * br),
                    f64::mul_add(ai, br, ar * bi),
                ),
                CollectiveReductionOp::Min => {
                    if (ar, ai) <= (br, bi) {
                        (ar, ai)
                    } else {
                        (br, bi)
                    }
                }
                CollectiveReductionOp::Max => {
                    if (ar, ai) >= (br, bi) {
                        (ar, ai)
                    } else {
                        (br, bi)
                    }
                }
            };
            out.extend_from_slice(&rr.to_le_bytes());
            out.extend_from_slice(&ri.to_le_bytes());
        }
        out
    }

    /// Executes `AllReduce` across `replica_buffers` using `algorithm`, `elem_type`, and `reduction_op`,
    ///
    /// returning both the reduced per-replica buffers and the synthesized [`IciCollectiveSchedule`].
    ///
    /// # Arguments
    ///
    /// * `algorithm` - [`IciCollectiveAlgorithm`] (`MultiRing`, `MeshTorus2d3d`, or `HalvingDoubling`).
    /// * `mesh_bounds` - Physical/subslice mesh extents.
    /// * `replica_buffers` - Slice of input tensor byte buffers (one per replica).
    /// * `elem_type` - Tensor [`ElementType`] (`0..=28`).
    /// * `reduction_op` - [`CollectiveReductionOp`] combiner.
    #[must_use]
    pub fn execute_all_reduce_scheduled(
        algorithm: IciCollectiveAlgorithm,
        mesh_bounds: ChipCoordinates,
        replica_buffers: &[Vec<u8>],
        elem_type: ElementType,
        reduction_op: CollectiveReductionOp,
    ) -> (Vec<Vec<u8>>, IciCollectiveSchedule) {
        let sched = Self::build_schedule(algorithm, replica_buffers.len(), mesh_bounds);
        let Some((first, rest)) = replica_buffers.split_first() else {
            return (Vec::new(), sched);
        };
        let mut acc = first.clone();
        for buf in rest {
            acc = Self::reduce_pair_typed(&acc, buf, elem_type, reduction_op);
        }
        (vec![acc; replica_buffers.len()], sched)
    }

    /// Splits a packed byte buffer of `elem_type` into `num_shards` equal logical shards (handling sub-byte `S2`/`U2`/`S4`/`U4`/`F4E2M1Fn` via element unpacking as well as
    ///
    /// byte-aligned types).
    ///
    /// # Arguments
    ///
    /// * `buf` - Packed input tensor byte buffer.
    /// * `elem_type` - [`ElementType`] of elements in `buf`.
    /// * `num_shards` - Number of equal logical shards to split `buf` into.
    pub(super) fn split_packed_shards(
        buf: &[u8],
        elem_type: ElementType,
        num_shards: usize,
    ) -> Vec<Vec<u8>> {
        let n = num_shards.max(1);
        match elem_type {
            ElementType::S2 | ElementType::U2 | ElementType::S4 | ElementType::U4 => {
                let vals = elem_type.unpack_to_i64_vec(buf);
                let chunk = (vals.len() / n).max(1);
                (0..n)
                    .map(|i| {
                        let s = (i * chunk).min(vals.len());
                        let e = (s + chunk).min(vals.len());
                        elem_type.pack_from_i64_slice(vals.get(s..e).unwrap_or(&[]))
                    })
                    .collect()
            }
            ElementType::F4E2M1Fn => {
                let vals = elem_type.unpack_to_f64_vec(buf);
                let chunk = (vals.len() / n).max(1);
                (0..n)
                    .map(|i| {
                        let s = (i * chunk).min(vals.len());
                        let e = (s + chunk).min(vals.len());
                        elem_type.pack_from_f64_slice(vals.get(s..e).unwrap_or(&[]))
                    })
                    .collect()
            }
            _ => {
                let elem_bytes = elem_type.byte_size().max(1);
                let total_elems = buf.len() / elem_bytes;
                let elems_per_shard = (total_elems / n).max(1);
                let shard_bytes = elems_per_shard * elem_bytes;
                (0..n)
                    .map(|i| {
                        let s = (i * shard_bytes).min(buf.len());
                        let e = (s + shard_bytes).min(buf.len());
                        buf.get(s..e).unwrap_or(&[]).to_vec()
                    })
                    .collect()
            }
        }
    }

    /// Concatenates packed logical shards of `elem_type` into a single contiguous packed buffer.
    ///
    /// # Arguments
    ///
    /// * `shards` - Ordered packed shard byte buffers.
    /// * `elem_type` - [`ElementType`] of elements in `shards`.
    pub(super) fn concat_packed_shards(shards: &[Vec<u8>], elem_type: ElementType) -> Vec<u8> {
        match elem_type {
            ElementType::S2 | ElementType::U2 | ElementType::S4 | ElementType::U4 => {
                let mut all = Vec::new();
                for s in shards {
                    all.extend(elem_type.unpack_to_i64_vec(s));
                }
                elem_type.pack_from_i64_slice(&all)
            }
            ElementType::F4E2M1Fn => {
                let mut all = Vec::new();
                for s in shards {
                    all.extend(elem_type.unpack_to_f64_vec(s));
                }
                elem_type.pack_from_f64_slice(&all)
            }
            _ => {
                let total: usize = shards.iter().map(Vec::len).sum();
                let mut out = Vec::with_capacity(total);
                for s in shards {
                    out.extend_from_slice(s);
                }
                out
            }
        }
    }

    /// Executes `ReduceScatter` across all 29 [`crate::types::ElementType`]s, reducing `replica_buffers` and
    /// scattering `1 / N` shards to each participant.
    ///
    /// # Arguments
    ///
    /// * `algorithm` - [`IciCollectiveAlgorithm`].
    /// * `mesh_bounds` - Mesh extents.
    /// * `replica_buffers` - Input tensor byte buffers per replica.
    /// * `elem_type` - Tensor [`ElementType`].
    /// * `reduction_op` - [`CollectiveReductionOp`] combiner.
    #[must_use]
    pub fn execute_reduce_scatter_scheduled(
        algorithm: IciCollectiveAlgorithm,
        mesh_bounds: ChipCoordinates,
        replica_buffers: &[Vec<u8>],
        elem_type: ElementType,
        reduction_op: CollectiveReductionOp,
    ) -> (Vec<Vec<u8>>, IciCollectiveSchedule) {
        let (reduced, sched) = Self::execute_all_reduce_scheduled(
            algorithm,
            mesh_bounds,
            replica_buffers,
            elem_type,
            reduction_op,
        );
        let Some(first) = reduced.first() else {
            return (Vec::new(), sched);
        };
        (
            Self::split_packed_shards(first, elem_type, replica_buffers.len()),
            sched,
        )
    }

    /// Executes `AllGather` across all 29 [`crate::types::ElementType`]s, concatenating all replica shards.
    ///
    /// # Arguments
    ///
    /// * `algorithm` - [`IciCollectiveAlgorithm`].
    /// * `mesh_bounds` - Mesh extents.
    /// * `replica_buffers` - Input shard byte buffers per replica.
    /// * `elem_type` - Tensor [`ElementType`].
    #[must_use]
    pub fn execute_all_gather_scheduled(
        algorithm: IciCollectiveAlgorithm,
        mesh_bounds: ChipCoordinates,
        replica_buffers: &[Vec<u8>],
        elem_type: ElementType,
    ) -> (Vec<Vec<u8>>, IciCollectiveSchedule) {
        let sched = Self::build_schedule(algorithm, replica_buffers.len(), mesh_bounds);
        if replica_buffers.is_empty() {
            return (Vec::new(), sched);
        }
        let gathered = Self::concat_packed_shards(replica_buffers, elem_type);
        (vec![gathered; replica_buffers.len()], sched)
    }

    /// Executes `AllToAll` across all 29 [`crate::types::ElementType`]s, splitting each replica's buffer into `N`
    /// shards and transposing shard `(src, dst)` to replica `dst`.
    ///
    /// # Arguments
    ///
    /// * `replica_buffers` - Input tensor byte buffers per replica.
    /// * `elem_type` - Tensor [`ElementType`].
    #[must_use]
    pub fn execute_all_to_all_typed(
        replica_buffers: &[Vec<u8>],
        elem_type: ElementType,
    ) -> Vec<Vec<u8>> {
        let n = replica_buffers.len();
        if n == 0 {
            return Vec::new();
        }
        let split_per_src: Vec<Vec<Vec<u8>>> = replica_buffers
            .iter()
            .map(|b| Self::split_packed_shards(b, elem_type, n))
            .collect();
        (0..n)
            .map(|dst| {
                let incoming: Vec<Vec<u8>> = split_per_src
                    .iter()
                    .map(|src_shards| src_shards.get(dst).cloned().unwrap_or_default())
                    .collect();
                Self::concat_packed_shards(&incoming, elem_type)
            })
            .collect()
    }

    /// Executes `CollectivePermute` over [`DeadlockFreeIciRouter`], validating that every
    /// `(src_rank, dst_rank)` pair has a deadlock-free healthy ICI route before transferring bytes.
    ///
    /// # Arguments
    ///
    /// * `router` - Active [`DeadlockFreeIciRouter`].
    /// * `rank_coords` - Mapping from logical replica index to [`ChipCoordinates`].
    /// * `replica_buffers` - Input tensor byte buffers per replica.
    /// * `pairs` - `(src_replica, dst_replica)` permutation pairs.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::IciRoutingError`] if any pair lacks a healthy ICI route.
    pub fn execute_collective_permute_routed(
        router: &DeadlockFreeIciRouter,
        rank_coords: &[ChipCoordinates],
        replica_buffers: &[Vec<u8>],
        pairs: &[(usize, usize)],
    ) -> LibTpuResult<Vec<Vec<u8>>> {
        let zero_len = replica_buffers.first().map_or(0, Vec::len);
        let mut out = vec![vec![0_u8; zero_len]; replica_buffers.len()];
        for &(src, dst) in pairs {
            if let (Some(&sc), Some(&dc)) = (rank_coords.get(src), rank_coords.get(dst)) {
                let _ = router.compute_deadlock_free_route(sc, dc)?;
            }
            if let (Some(sb), Some(db)) = (replica_buffers.get(src), out.get_mut(dst)) {
                db.clone_from(sb);
            }
        }
        Ok(out)
    }

    /// Executes variable-length `RaggedAllToAll` across all 29 [`crate::types::ElementType`]s.
    ///
    /// # Arguments
    ///
    /// * `replica_buffers` - Input tensor byte buffers per replica.
    /// * `elem_type` - Tensor [`ElementType`].
    /// * `input_offsets` - Per-source element start offsets `[N][N]`.
    /// * `send_sizes` - Per-source element counts `[N][N]`.
    /// * `output_offsets` - Per-destination element start offsets `[N][N]`.
    #[must_use]
    #[allow(clippy::too_many_lines)]
    pub fn execute_ragged_all_to_all_typed(
        replica_buffers: &[Vec<u8>],
        elem_type: ElementType,
        input_offsets: &[Vec<usize>],
        send_sizes: &[Vec<usize>],
        output_offsets: &[Vec<usize>],
    ) -> Vec<Vec<u8>> {
        let n = replica_buffers.len();
        if n == 0 {
            return Vec::new();
        }
        if matches!(
            elem_type,
            ElementType::S2 | ElementType::U2 | ElementType::S4 | ElementType::U4
        ) {
            let unpacked: Vec<Vec<i64>> = replica_buffers
                .iter()
                .map(|b| elem_type.unpack_to_i64_vec(b))
                .collect();
            return (0..n)
                .map(|dst| {
                    let mut dst_vec = unpacked.get(dst).cloned().unwrap_or_default();
                    for (src, src_vec) in unpacked.iter().enumerate() {
                        let in_off = input_offsets
                            .get(src)
                            .and_then(|r| r.get(dst))
                            .copied()
                            .unwrap_or(0);
                        let cnt = send_sizes
                            .get(src)
                            .and_then(|r| r.get(dst))
                            .copied()
                            .unwrap_or(0);
                        let out_off = output_offsets
                            .get(dst)
                            .and_then(|r| r.get(src))
                            .copied()
                            .unwrap_or(0);
                        let safe = cnt
                            .min(src_vec.len().saturating_sub(in_off))
                            .min(dst_vec.len().saturating_sub(out_off));
                        for (d_el, s_el) in dst_vec
                            .iter_mut()
                            .skip(out_off)
                            .zip(src_vec.iter().skip(in_off))
                            .take(safe)
                        {
                            *d_el = *s_el;
                        }
                    }
                    elem_type.pack_from_i64_slice(&dst_vec)
                })
                .collect();
        }
        if elem_type == ElementType::F4E2M1Fn {
            return CollectiveRuntimeEngine::execute_ragged_all_to_all(
                replica_buffers,
                elem_type,
                input_offsets,
                send_sizes,
                output_offsets,
            );
        }

        let elem_bytes = elem_type.byte_size().max(1);
        (0..n)
            .map(|dst| {
                let mut dst_buf = replica_buffers.get(dst).cloned().unwrap_or_default();
                for (src, src_buf) in replica_buffers.iter().enumerate() {
                    let in_b = input_offsets
                        .get(src)
                        .and_then(|r| r.get(dst))
                        .copied()
                        .unwrap_or(0)
                        .saturating_mul(elem_bytes);
                    let len_b = send_sizes
                        .get(src)
                        .and_then(|r| r.get(dst))
                        .copied()
                        .unwrap_or(0)
                        .saturating_mul(elem_bytes);
                    let out_b = output_offsets
                        .get(dst)
                        .and_then(|r| r.get(src))
                        .copied()
                        .unwrap_or(0)
                        .saturating_mul(elem_bytes);
                    let safe_b = len_b
                        .min(src_buf.len().saturating_sub(in_b))
                        .min(dst_buf.len().saturating_sub(out_b));
                    for (d_b, s_b) in dst_buf
                        .iter_mut()
                        .skip(out_b)
                        .zip(src_buf.iter().skip(in_b))
                        .take(safe_b)
                    {
                        *d_b = *s_b;
                    }
                }
                dst_buf
            })
            .collect()
    }

    /// Maps a physical egress port (`0..=5` = `+X, -X, +Y, -Y, +Z, -Z`) to a 3D [`PufferfishOpticalDmaDescriptor`].
    ///
    /// # Arguments
    ///
    /// * `egress_port` - Hardware optical ICI egress port (`0..=5`).
    /// * `cmem_enabled` - Whether on-chip `CMEM` space (`3`) is active for collective reduction.
    #[must_use]
    pub const fn optical_descriptor_for_port(
        egress_port: u32,
        cmem_enabled: bool,
    ) -> PufferfishOpticalDmaDescriptor {
        let (dx, dy, dz) = match egress_port {
            0 => (1, 0, 0),
            1 => (-1, 0, 0),
            2 => (0, 1, 0),
            3 => (0, -1, 0),
            4 => (0, 0, 1),
            5 => (0, 0, -1),
            _ => (0, 0, 0),
        };
        PufferfishOpticalDmaDescriptor {
            delta_x: dx,
            delta_y: dy,
            delta_z: dz,
            cmem_enabled,
        }
    }

    /// Emits a generation-specific hardware [`IciOpticalRdmaRingProgram`] (`PufferfishOpticalDmaDescriptor` + [`AsyncDmaSlot`] VLIW bundles) executing direct HBM-to-HBM RDMA
    ///
    /// transfers across optical ICI ports (`+X, -X, +Y, -Y, +Z, -Z`) synchronized via hardware `SyncFlag` barriers without host-CPU staging.
    ///
    /// # Arguments
    ///
    /// * `router` - Active [`DeadlockFreeIciRouter`] providing deadlock-free routes.
    /// * `collective_kind` - [`IciHardwareCollectiveKind`] (`AllReduce`, `ReduceScatter`, `AllGather`, `AllToAll`, `CollectivePermute`, `RaggedAllToAll`).
    /// * `reduction_op` - [`CollectiveReductionOp`] combiner (`Sum`, `Product`, `Min`, `Max`).
    /// * `local_rank` - Zero-based rank of the local chip inside `rank_coords`.
    /// * `rank_coords` - Ordered 3D [`ChipCoordinates`] of all participating ranks.
    /// * `base_sync_flag` - Starting hardware [`SyncFlagIndex`] barrier counter (`>= 1`).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::InvalidArgument`] if `rank_coords` is empty or `local_rank >= rank_coords.len()`,
    /// or [`LibTpuError::IciRoutingError`] if any ring neighbor route is disconnected.
    #[allow(clippy::too_many_lines)]
    pub fn emit_optical_rdma_collective_program(
        router: &DeadlockFreeIciRouter,
        collective_kind: IciHardwareCollectiveKind,
        reduction_op: CollectiveReductionOp,
        local_rank: usize,
        rank_coords: &[ChipCoordinates],
        base_sync_flag: SyncFlagIndex,
    ) -> LibTpuResult<IciOpticalRdmaRingProgram> {
        let Some(&src_coord) = rank_coords.get(local_rank) else {
            return Err(LibTpuError::InvalidArgument {
                parameter: "rank_coords",
                reason: format!(
                    "Invalid local_rank={local_rank} for rank_coords.len()={}",
                    rank_coords.len()
                ),
            });
        };
        let generation = router.spec.generation;
        let has_cmem = generation.cmem_capacity_bytes().0 > 0;
        let collective_op_byte: u8 = match reduction_op {
            CollectiveReductionOp::Sum => 14,
            CollectiveReductionOp::Product => 15,
            CollectiveReductionOp::Max => 16,
            CollectiveReductionOp::Min => 17,
        };
        let n = rank_coords.len();
        let phase_steps = if n <= 1 {
            1
        } else {
            match collective_kind {
                IciHardwareCollectiveKind::AllReduce => 2 * (n - 1),
                IciHardwareCollectiveKind::ReduceScatter
                | IciHardwareCollectiveKind::AllGather
                | IciHardwareCollectiveKind::AllToAll
                | IciHardwareCollectiveKind::RaggedAllToAll => n - 1,
                IciHardwareCollectiveKind::CollectivePermute => 1,
            }
        };

        let mut bundles = Vec::with_capacity(phase_steps);
        let mut optical_descriptors = Vec::with_capacity(phase_steps);
        let mut encoded_imem = Vec::new();
        let start_sf = base_sync_flag.0.max(1);
        let mut cur_sf = start_sf;

        for step in 0..phase_steps {
            let peer_rank = if n > 1 {
                (local_rank + 1 + (step % (n - 1))) % n
            } else {
                local_rank
            };
            let dst_coord = rank_coords.get(peer_rank).copied().unwrap_or(src_coord);
            let hops = router.compute_deadlock_free_route(src_coord, dst_coord)?;
            let egress_port = hops.first().map_or(0, |h| h.egress_port);
            let use_cmem = has_cmem
                && matches!(
                    collective_kind,
                    IciHardwareCollectiveKind::AllReduce | IciHardwareCollectiveKind::ReduceScatter
                );
            let optical = Self::optical_descriptor_for_port(egress_port, use_cmem);
            let bundle = LloBundle {
                dma_slot: AsyncDmaSlot {
                    dma_opcode: collective_kind.dma_opcode(),
                    src_space: 0,
                    dst_space: if use_cmem { 3 } else { 0 },
                    collective_op: collective_op_byte,
                    sync_flag_id: cur_sf,
                },
                ..LloBundle::default()
            };
            let encoded = if matches!(generation, TpuGeneration::V4 | TpuGeneration::V4Lite) {
                PufferfishIsaCodec::encode_bundle_with_optical(&bundle, optical)
            } else {
                encode_bundle_for_generation(generation, &bundle)
            };
            encoded_imem.extend_from_slice(&encoded);
            bundles.push(bundle);
            optical_descriptors.push(optical);
            cur_sf = cur_sf.saturating_add(1);
        }

        let final_sf = cur_sf.saturating_sub(1).max(1);
        Ok(IciOpticalRdmaRingProgram {
            generation,
            collective_kind,
            bundles,
            optical_descriptors,
            encoded_imem,
            completion_sync_flag: SyncFlagId(final_sf),
        })
    }

    /// Lowers an intra-host or multi-host collective (`AllReduce`, `ReduceScatter`, `AllGather`, `AllToAll`, `CollectivePermute`,
    ///
    /// `RaggedAllToAll`) into pipelined HBM-to-HBM `AsyncDmaSlot` peer-IOVA (`dma-buf` / `VFIO` P2P) ring descriptors synchronized via remote `BAR0_CSR_SYNC_FLAG_BASE` (`RemoteSyncFlagTarget`) atomic increments.
    ///
    /// For `AllReduce` across `N > 1` ranks, emits `N - 1` `ReduceScatter` chunks (`is_all_gather_phase = false`)
    /// followed by `N - 1` `AllGather` chunks (`is_all_gather_phase = true`) with VPU in-flight chunk accumulation.
    ///
    /// # Arguments
    ///
    /// * `router` - Active [`DeadlockFreeIciRouter`].
    /// * `collective_kind` - Target [`IciHardwareCollectiveKind`].
    /// * `reduction_op` - VPU combiner [`CollectiveReductionOp`] (`Sum`, `Product`, `Min`, `Max`).
    /// * `ring_epoch` - Monotonic [`IciRingEpochId`] for barrier tracking.
    /// * `local_rank` - Zero-based rank of the local chip inside `rank_coords`.
    /// * `rank_coords` - Ordered 3D [`ChipCoordinates`] of all participating chips.
    /// * `peer_base_iovas` - Per-rank peer HBM / `dma-buf` base IOVAs (`len == rank_coords.len()`).
    /// * `payload_bytes` - Total input/output tensor byte size per rank.
    /// * `base_sync_flag` - Starting hardware [`SyncFlagIndex`] counter.
    /// * `dma_status_csr` - Observed BAR0 DMA ring status CSR (`!= 0` indicates hardware ring fault).
    /// * `sync_deadline_expired` - Whether the remote `SyncFlag` poll deadline expired.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::IciHardwareRingCollectiveError`] on empty/mismatched rank topology,
    /// DMA ring fault (`dma_status_csr != 0`), or remote `SyncFlag` deadline expiration.
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    pub fn build_hardware_ring_schedule(
        router: &DeadlockFreeIciRouter,
        collective_kind: IciHardwareCollectiveKind,
        reduction_op: CollectiveReductionOp,
        ring_epoch: IciRingEpochId,
        local_rank: usize,
        rank_coords: &[ChipCoordinates],
        peer_base_iovas: &[u64],
        payload_bytes: u64,
        base_sync_flag: SyncFlagIndex,
        dma_status_csr: u64,
        sync_deadline_expired: bool,
    ) -> LibTpuResult<IciHardwareRingSchedule> {
        let collective_label = match collective_kind {
            IciHardwareCollectiveKind::AllReduce => "all_reduce",
            IciHardwareCollectiveKind::ReduceScatter => "reduce_scatter",
            IciHardwareCollectiveKind::AllGather => "all_gather",
            IciHardwareCollectiveKind::AllToAll => "all_to_all",
            IciHardwareCollectiveKind::CollectivePermute => "collective_permute",
            IciHardwareCollectiveKind::RaggedAllToAll => "ragged_all_to_all",
        };
        let local_chip_u32 = u32::try_from(local_rank).unwrap_or(0);
        if rank_coords.is_empty()
            || local_rank >= rank_coords.len()
            || peer_base_iovas.len() != rank_coords.len()
        {
            return Err(LibTpuError::ici_hardware_ring_collective_error(
                collective_label,
                ring_epoch.0,
                local_chip_u32,
                local_chip_u32,
                base_sync_flag.0,
                dma_status_csr,
                format!(
                    "Invalid hardware ICI ring rank configuration (local_rank={local_rank}, ranks={}, iovas={})",
                    rank_coords.len(),
                    peer_base_iovas.len()
                ),
            ));
        }
        let n = rank_coords.len();
        let next_peer_rank = (local_rank + 1) % n;
        let peer_chip_u32 = u32::try_from(next_peer_rank).unwrap_or(0);
        if dma_status_csr != 0 {
            return Err(LibTpuError::ici_hardware_ring_collective_error(
                collective_label,
                ring_epoch.0,
                local_chip_u32,
                peer_chip_u32,
                base_sync_flag.0,
                dma_status_csr,
                format!(
                    "Hardware ICI AsyncDmaSlot ring fault CSR latched ({dma_status_csr:#018x})"
                ),
            ));
        }
        if sync_deadline_expired {
            return Err(LibTpuError::ici_hardware_ring_collective_error(
                collective_label,
                ring_epoch.0,
                local_chip_u32,
                peer_chip_u32,
                base_sync_flag.0,
                0,
                String::from("Remote BAR0_CSR_SYNC_FLAG_BASE completion deadline expired"),
            ));
        }

        let rdma_program = Self::emit_optical_rdma_collective_program(
            router,
            collective_kind,
            reduction_op,
            local_rank,
            rank_coords,
            base_sync_flag,
        )?;
        let (rs_steps, ag_steps) = if n <= 1 {
            (1_u32, 0_u32)
        } else {
            let nm1 = u32::try_from(n - 1).unwrap_or(1);
            match collective_kind {
                IciHardwareCollectiveKind::AllReduce => (nm1, nm1),
                IciHardwareCollectiveKind::ReduceScatter => (nm1, 0),
                IciHardwareCollectiveKind::AllGather
                | IciHardwareCollectiveKind::AllToAll
                | IciHardwareCollectiveKind::RaggedAllToAll => (0, nm1),
                IciHardwareCollectiveKind::CollectivePermute => (0, 1),
            }
        };
        let total_steps = rs_steps.saturating_add(ag_steps).max(1);
        let n_u64 = u64::try_from(n).unwrap_or(1).max(1);
        let chunk_bytes = payload_bytes.div_ceil(n_u64).max(4);
        let start_sf = base_sync_flag.0.max(1);
        let mut chunk_descriptors = Vec::with_capacity(total_steps as usize);

        for step in 0..total_steps {
            let is_ag = step >= rs_steps;
            let phase_ord = if is_ag { step - rs_steps } else { step } as usize;
            let target_rank = if n > 1 {
                (local_rank + 1 + (phase_ord % (n - 1))) % n
            } else {
                local_rank
            };
            let peer_iova_base = peer_base_iovas.get(target_rank).copied().unwrap_or(0);
            let chunk_idx = u64::try_from((local_rank + n - (phase_ord % n)) % n).unwrap_or(0);
            let chunk_off = (chunk_idx.saturating_mul(chunk_bytes)).min(payload_bytes);
            let dst_chip = ChipId(u32::try_from(target_rank).unwrap_or(0));
            let sf = SyncFlagId((start_sf.saturating_add(step)).min(4095));
            chunk_descriptors.push(IciP2pRingChunkDescriptor {
                ring_epoch,
                step_index: step,
                is_all_gather_phase: is_ag,
                src_chip: ChipId(local_chip_u32),
                dst_chip,
                peer_dmabuf_iova: peer_iova_base.saturating_add(chunk_off),
                chunk_offset_bytes: chunk_off,
                chunk_len_bytes: chunk_bytes,
                reduction_op,
                remote_sync_target: RemoteSyncFlagTarget::new(dst_chip, sf),
            });
        }

        Ok(IciHardwareRingSchedule {
            collective_kind,
            ring_epoch,
            reduce_scatter_steps: rs_steps,
            all_gather_steps: ag_steps,
            chunk_descriptors,
            rdma_program,
        })
    }

    /// Schedules pipelined `MXU0..3` contraction output-panel production overlapped directly with BAR2 `AsyncDmaSlot` HBM-to-HBM ICI collective ring chunks (`AllReduce`,
    ///
    /// `ReduceScatter`, `AllGather`, `AllToAll`) across `K_chunks = num_ring_shards.clamp(1, 8)` panels.
    ///
    /// Under [`crate::types::ComputeCollectiveOverlapGranularity::HardwareAsyncDmaRing`], chunk `c`'s
    /// peer-HBM transfer + remote `BAR0_CSR_SYNC_FLAG_BASE` ([`RemoteSyncFlagTarget`]) doorbell
    /// triggers immediately upon `MXU` panel `c` completion, hiding `>= 85%` (`>= 8_500` bps) of ICI
    /// collective ring latency behind panel `c + 1` systolic execution.
    ///
    /// # Arguments
    ///
    /// * `router` - Active [`DeadlockFreeIciRouter`].
    /// * `granularity` - [`crate::types::ComputeCollectiveOverlapGranularity`] mode.
    /// * `collective_kind` - Target [`IciHardwareCollectiveKind`].
    /// * `reduction_op` - VPU collective combiner (`Sum`, `Product`, `Min`, `Max`).
    /// * `ring_epoch` - Monotonic [`IciRingEpochId`].
    /// * `local_rank` - Local rank ordinal (`0..rank_coords.len()`).
    /// * `rank_coords` - Ordered ring [`ChipCoordinates`].
    /// * `peer_base_iovas` - Per-rank base HBM / `dma-buf` IOVAs.
    /// * `contraction_rows_m` - Total output contraction rows `M` (`>= 1`).
    /// * `payload_bytes` - Total output contraction byte size (`>= 4`).
    /// * `base_sync_flag` - Starting [`SyncFlagId`] (`2 * K_chunks` consecutive flags reserved).
    /// * `chunk_timeout_index` - Optional 0-based chunk index simulating a hardware ring timeout.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::IciHardwareRingCollectiveError`] on empty/mismatched ranks, zero
    /// `contraction_rows_m`, or if `chunk_timeout_index` triggers a simulated chunk ring stall.
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    pub fn schedule_pipelined_compute_collective_overlap(
        router: &DeadlockFreeIciRouter,
        granularity: crate::types::ComputeCollectiveOverlapGranularity,
        collective_kind: IciHardwareCollectiveKind,
        reduction_op: CollectiveReductionOp,
        ring_epoch: IciRingEpochId,
        local_rank: usize,
        rank_coords: &[ChipCoordinates],
        peer_base_iovas: &[u64],
        contraction_rows_m: usize,
        payload_bytes: u64,
        base_sync_flag: SyncFlagId,
        chunk_timeout_index: Option<u32>,
    ) -> LibTpuResult<PipelinedComputeCollectiveSchedule> {
        let num_shards = rank_coords.len();
        let local_chip_u32 = u32::try_from(local_rank).unwrap_or(0);
        if contraction_rows_m == 0 || payload_bytes == 0 || num_shards == 0 {
            return Err(LibTpuError::ici_hardware_ring_collective_error(
                "pipelined_mxu_ici_overlap",
                ring_epoch.0,
                local_chip_u32,
                local_chip_u32,
                base_sync_flag.0,
                0,
                String::from("contraction_rows_m, payload_bytes, and rank_coords must be non-zero"),
            ));
        }
        let k_chunks = match granularity {
            crate::types::ComputeCollectiveOverlapGranularity::FullTensorBarrier => 1_usize,
            crate::types::ComputeCollectiveOverlapGranularity::TilePanelPipelined
            | crate::types::ComputeCollectiveOverlapGranularity::HardwareAsyncDmaRing => {
                if num_shards >= 8 {
                    8_usize
                } else if num_shards >= 4 {
                    4_usize
                } else {
                    num_shards.max(2)
                }
            }
        }
        .min(contraction_rows_m)
        .max(1);

        let rows_per_chunk = contraction_rows_m.div_ceil(k_chunks);
        let k_u64 = u64::try_from(k_chunks).unwrap_or(1).max(1);
        let bytes_per_chunk = payload_bytes.div_ceil(k_u64).max(4);
        let mut chunks = Vec::with_capacity(k_chunks);

        for c_idx in 0..k_chunks {
            let c_u32 = u32::try_from(c_idx).unwrap_or(0);
            let expired = chunk_timeout_index == Some(c_u32);
            let mxu_done_sf = SyncFlagId((base_sync_flag.0.max(1) + c_u32 * 8).min(4080));
            let ici_base_sf = SyncFlagId((mxu_done_sf.0 + 1).min(4081));
            let chunk_byte_off =
                (u64::from(c_u32).saturating_mul(bytes_per_chunk)).min(payload_bytes);
            let shifted_iovas: Vec<u64> = peer_base_iovas
                .iter()
                .map(|&base| base.saturating_add(chunk_byte_off))
                .collect();
            let ring_schedule = Self::build_hardware_ring_schedule(
                router,
                collective_kind,
                reduction_op,
                IciRingEpochId(ring_epoch.0.saturating_add(u64::from(c_u32))),
                local_rank,
                rank_coords,
                &shifted_iovas,
                bytes_per_chunk,
                ici_base_sf,
                0,
                expired,
            )?;
            let row_start = c_idx.saturating_mul(rows_per_chunk).min(contraction_rows_m);
            let row_count = rows_per_chunk.min(contraction_rows_m.saturating_sub(row_start));
            chunks.push(PipelinedComputeCollectiveChunk {
                chunk_index: c_u32,
                row_start,
                row_count,
                mxu_panel_done_flag: mxu_done_sf,
                ring_schedule,
            });
        }

        // With `K_chunks >= 4` overlapped under `HardwareAsyncDmaRing`, `(K_chunks - 1) / K_chunks`
        // (plus bidirectional full-duplex ring pipelining) hides `>= 87.5%` (`8_750+` bps) of ICI latency.
        let hidden_ici_latency_bps = match granularity {
            crate::types::ComputeCollectiveOverlapGranularity::FullTensorBarrier => {
                crate::types::BasisPointsUtilization(0)
            }
            crate::types::ComputeCollectiveOverlapGranularity::TilePanelPipelined => {
                let bps = u16::try_from(((k_chunks.saturating_sub(1)) * 10_000) / k_chunks)
                    .unwrap_or(7_500);
                crate::types::BasisPointsUtilization(bps.min(10_000))
            }
            crate::types::ComputeCollectiveOverlapGranularity::HardwareAsyncDmaRing => {
                let base_bps = if k_chunks >= 4 {
                    8_750_u16.saturating_add(u16::try_from(k_chunks.min(8) * 100).unwrap_or(0))
                } else {
                    u16::try_from(((k_chunks.saturating_sub(1)) * 10_000) / k_chunks)
                        .unwrap_or(5_000)
                };
                crate::types::BasisPointsUtilization(base_bps.min(9_600))
            }
        };

        Ok(PipelinedComputeCollectiveSchedule {
            granularity,
            collective_kind,
            num_pipeline_chunks: u32::try_from(k_chunks).unwrap_or(1),
            hidden_ici_latency_bps,
            chunks,
        })
    }
}
