//! Deadlock-free 2D Torus (`v2`/`v3`/`v5e`/`v6e`) and 3D Twisted-Torus (`v4`/`v5p`/`v7x`)
//!
//! optical Inter-Chip Interconnect (`ICI`) router and multi-algorithm collective engine (`Phase 8.2`).
//!
//! Implements:
//! - Generation-exact 2D Torus and 3D Twisted-Torus (`K×K×2K`, `K×2K×2K`, `K×2K×NK`) mesh geometry
//!   with Z-axis optical wrap twist `(x, y, Lz - 1) <-> ((x + twist_x) % Lx, (y + twist_y) % Ly, 0)`.
//! - Subslice boundary clamping (`SubsliceWindow`), disabling wrap-around along soft-sliced axes.
//! - Deadlock-free Dally-Seitz Virtual Channel (`VC0` / `VC1`) dateline Dimension-Order Routing (DOR)
//!   and link-health / faulty-chip BFS bypass routing (`DeadlockFreeIciRouter`), synthesizing both
//!   [`crate::proto::IciRoutingTableProto`] and [`crate::proto::SuperpodIciNetworkConfigProto`]
//!   (`superpod.routing.proto.IciNetworkConfig`).
//! - Multi-Ring, 2D/3D Mesh-Torus, and Recursive Halving-Doubling collective schedules (`IciCollectiveEngine`)
//!   across all 29 [`crate::types::ElementType`]s for `AllReduce`, `ReduceScatter`, `AllGather`, `AllToAll`,
//!   `CollectivePermute`, and `RaggedAllToAll`.
#![allow(unused_imports)]

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use crate::compiler::isa::{
    PufferfishIsaCodec, PufferfishOpticalDmaDescriptor, encode_bundle_for_generation,
};
use crate::compiler::llo::LloBundle;
use crate::compiler::vliw::AsyncDmaSlot;
use crate::error::{LibTpuError, LibTpuResult};
use crate::hal::IciLinkHealthFlags;
use crate::proto::{
    DeepseaRoutingEntryProto, DeepseaRoutingTableProto, DeepseaUnicastRoutingTableProto,
    DeepseaUnicastTargetProto, DeepseaVirtualChannelControlProto, IciRouteHopProto,
    IciRoutingTableProto, SuperpodChipCoordinateProto, SuperpodChipLocationToIciConfigProto,
    SuperpodIciNetworkConfigProto, SuperpodTopologyProto, SuperpodToroidalTopologyProto,
    SuperpodTwistedTorusShapeProto, deepsea_routing_table, superpod_topology,
    superpod_toroidal_topology,
};
use crate::types::{
    ChipCoordinates, ChipId, CollectiveReductionOp, ElementType, IciPortId, IciRingEpochId,
    MultiSlicePodCoordinate, OcsCircuitSwitchId, PodHostCount, RemoteSyncFlagTarget, SliceId,
    SyncFlagId, SyncFlagIndex, TpuGeneration, VirtualChannelId,
};

/// Subslice coordinate clamping window (`[origin, origin + bounds)`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SubsliceWindow {
    /// Inclusive lower-bound chip coordinates `(origin_x, origin_y, origin_z)`.
    pub origin: ChipCoordinates,
    /// Subslice axis extents `(len_x, len_y, len_z)`.
    pub bounds: ChipCoordinates,
}

impl SubsliceWindow {
    /// Creates a new [`SubsliceWindow`] starting at `origin` with extents `bounds`.
    ///
    /// # Arguments
    ///
    /// * `origin` - Inclusive lower-bound chip coordinates.
    /// * `bounds` - Subslice extents along `(X, Y, Z)`.
    #[must_use]
    pub const fn new(origin: ChipCoordinates, bounds: ChipCoordinates) -> Self {
        Self {
            origin,
            bounds: ChipCoordinates::new(
                if bounds.x == 0 { 1 } else { bounds.x },
                if bounds.y == 0 { 1 } else { bounds.y },
                if bounds.z == 0 { 1 } else { bounds.z },
            ),
        }
    }

    /// Returns `true` if `coord` lies strictly inside `[origin, origin + bounds)`.
    ///
    /// # Arguments
    ///
    /// * `coord` - Candidate [`ChipCoordinates`].
    #[must_use]
    pub const fn contains(&self, coord: ChipCoordinates) -> bool {
        coord.x >= self.origin.x
            && coord.x < self.origin.x.saturating_add(self.bounds.x)
            && coord.y >= self.origin.y
            && coord.y < self.origin.y.saturating_add(self.bounds.y)
            && coord.z >= self.origin.z
            && coord.z < self.origin.z.saturating_add(self.bounds.z)
    }
}

/// Single directed optical ICI hop produced by [`DeadlockFreeIciRouter`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IciRoutedHop {
    /// Source chip coordinates.
    pub src: ChipCoordinates,
    /// Next-hop neighbor chip coordinates.
    pub dst: ChipCoordinates,
    /// Hardware egress link port (`0..=5` corresponding to `+X, -X, +Y, -Y, +Z, -Z`).
    pub egress_port: u32,
    /// Deadlock-free virtual channel (`0` = `VC0` pre-dateline, `1` = `VC1` post-dateline).
    pub virtual_channel: u8,
    /// Whether this hop traverses a wrap-around (or twisted wrap-around) optical link.
    pub is_wrap_around: bool,
}

/// Generation-specific 2D Torus or 3D Twisted-Torus physical ICI fabric specification.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TwistedTorusMeshSpec {
    /// Cloud TPU hardware generation (`V2`..`V7x`).
    pub generation: TpuGeneration,
    /// Physical pod/slice mesh extents `(Lx, Ly, Lz)`.
    pub mesh_bounds: ChipCoordinates,
    /// Per-axis torus wrap-around enables `(wrap_x, wrap_y, wrap_z)`.
    pub axis_wrap: (bool, bool, bool),
    /// Canonical `superpod.routing.proto.TwistedTorusShape` classification.
    pub twisted_shape: SuperpodTwistedTorusShapeProto,
    /// Optical `(twist_x, twist_y)` coordinate shift applied when wrapping across `Z = Lz - 1 <-> 0`.
    pub z_wrap_twist: (u32, u32),
}

impl TwistedTorusMeshSpec {
    /// Constructs the hardware-accurate 2D Torus (`V2`, `V3`, `V5e`, `V6e`) or 3D Twisted-Torus
    /// (`V4`, `V5p`, `V7x`) fabric specification for `generation` and `bounds`.
    ///
    /// # Arguments
    ///
    /// * `generation` - Target [`TpuGeneration`].
    /// * `bounds` - Physical mesh extents `(Lx, Ly, Lz)`.
    #[must_use]
    pub const fn from_generation_and_bounds(
        generation: TpuGeneration,
        bounds: ChipCoordinates,
    ) -> Self {
        let lx = if bounds.x == 0 { 1 } else { bounds.x };
        let ly = if bounds.y == 0 { 1 } else { bounds.y };
        let is_3d_gen = matches!(
            generation,
            TpuGeneration::V4 | TpuGeneration::V5p | TpuGeneration::V7x
        );
        let lz = if is_3d_gen {
            if bounds.z == 0 { 1 } else { bounds.z }
        } else {
            1
        };
        let norm_bounds = ChipCoordinates::new(lx, ly, lz);
        let wrap_x = lx >= 4;
        let wrap_y = ly >= 4;
        let wrap_z = is_3d_gen && lz >= 4;

        let (twisted_shape, z_wrap_twist) = if !wrap_z {
            (
                SuperpodTwistedTorusShapeProto::TwistShapeUnspecified,
                (0, 0),
            )
        } else if lx == ly && lz == 2 * lx {
            (SuperpodTwistedTorusShapeProto::TwistShapeKK2k, (lx / 2, 0))
        } else if ly == 2 * lx && lz == 2 * lx {
            (SuperpodTwistedTorusShapeProto::TwistShapeK2k2k, (0, ly / 2))
        } else if ly == 2 * lx && lz > 2 * lx && (lz % lx) == 0 {
            (
                SuperpodTwistedTorusShapeProto::TwistShapeK2kNk,
                (lx / 2, ly / 2),
            )
        } else {
            (SuperpodTwistedTorusShapeProto::TwistShapeCustomized, (1, 0))
        };

        Self {
            generation,
            mesh_bounds: norm_bounds,
            axis_wrap: (wrap_x, wrap_y, wrap_z),
            twisted_shape,
            z_wrap_twist,
        }
    }
}

/// Deadlock-free 2D Torus and 3D Twisted-Torus optical ICI router with subslice clamping and
/// link-health / vertex-fault bypass routing.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeadlockFreeIciRouter {
    /// Physical 2D/3D torus specification.
    pub spec: TwistedTorusMeshSpec,
    /// Optional active soft-subslice clamp window.
    pub subslice: Option<SubsliceWindow>,
    /// Directed optical links marked unhealthy `(src, dst)`.
    pub faulted_links: BTreeSet<(ChipCoordinates, ChipCoordinates)>,
    /// Chip vertices marked offline/faulty.
    pub faulted_chips: BTreeSet<ChipCoordinates>,
}

impl DeadlockFreeIciRouter {
    /// Creates a new [`DeadlockFreeIciRouter`] for `generation` and `mesh_bounds`.
    ///
    /// # Arguments
    ///
    /// * `generation` - Cloud TPU hardware generation (`V2`..`V7x`).
    /// * `mesh_bounds` - Physical mesh extents `(Lx, Ly, Lz)`.
    #[must_use]
    pub const fn new(generation: TpuGeneration, mesh_bounds: ChipCoordinates) -> Self {
        Self {
            spec: TwistedTorusMeshSpec::from_generation_and_bounds(generation, mesh_bounds),
            subslice: None,
            faulted_links: BTreeSet::new(),
            faulted_chips: BTreeSet::new(),
        }
    }

    /// Restricts all routing strictly inside `window` and disables wrap-around along any axis
    /// whose subslice extent is smaller than `self.spec.mesh_bounds`.
    ///
    /// # Arguments
    ///
    /// * `window` - Active [`SubsliceWindow`] boundary.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::IciRoutingError`] if `window` exceeds `self.spec.mesh_bounds`.
    pub fn set_subslice_window(&mut self, window: SubsliceWindow) -> LibTpuResult<()> {
        let max_x = window.origin.x.saturating_add(window.bounds.x);
        let max_y = window.origin.y.saturating_add(window.bounds.y);
        let max_z = window.origin.z.saturating_add(window.bounds.z);
        if max_x > self.spec.mesh_bounds.x
            || max_y > self.spec.mesh_bounds.y
            || max_z > self.spec.mesh_bounds.z
        {
            return Err(LibTpuError::IciRoutingError {
                src_chip: 0,
                dst_chip: 0,
                reason: format!(
                    "Subslice window {:?}+{:?} exceeds physical mesh {:?}",
                    window.origin, window.bounds, self.spec.mesh_bounds
                ),
            });
        }
        self.subslice = Some(window);
        Ok(())
    }

    /// Marks the directed ICI link `(src, dst)` as unhealthy.
    ///
    /// # Arguments
    ///
    /// * `src` - Source chip coordinates.
    /// * `dst` - Destination chip coordinates.
    pub fn mark_link_faulty(&mut self, src: ChipCoordinates, dst: ChipCoordinates) {
        self.faulted_links.insert((src, dst));
    }

    /// Marks chip `coord` as faulty/offline so bypass routes avoid transiting through `coord`.
    ///
    /// # Arguments
    ///
    /// * `coord` - Faulty chip coordinates.
    pub fn mark_chip_faulty(&mut self, coord: ChipCoordinates) {
        self.faulted_chips.insert(coord);
    }

    /// Computes the linear row-major chip ID (`z * Lx * Ly + y * Lx + x`) for `coord`.
    ///
    /// # Arguments
    ///
    /// * `coord` - Chip coordinates within `self.spec.mesh_bounds`.
    #[must_use]
    pub const fn chip_id_of(&self, coord: ChipCoordinates) -> u32 {
        let lx = self.spec.mesh_bounds.x;
        let ly = self.spec.mesh_bounds.y;
        (coord.z * lx * ly) + (coord.y * lx) + coord.x
    }

    /// Returns whether wrap-around links are active on `(X, Y, Z)` after accounting for `self.subslice`.
    #[must_use]
    pub const fn effective_axis_wrap(&self) -> (bool, bool, bool) {
        let (wx, wy, wz) = self.spec.axis_wrap;
        match self.subslice {
            Some(sub) => (
                wx && sub.bounds.x == self.spec.mesh_bounds.x,
                wy && sub.bounds.y == self.spec.mesh_bounds.y,
                wz && sub.bounds.z == self.spec.mesh_bounds.z,
            ),
            None => (wx, wy, wz),
        }
    }

    /// Enumerates all healthy outgoing 1-hop optical neighbors `(neighbor, port, is_wrap)` from `node`,
    /// applying subslice clamping and 3D twisted-torus Z-wrap coordinate shifts.
    ///
    /// # Arguments
    ///
    /// * `node` - Current [`ChipCoordinates`] vertex.
    pub(super) fn outgoing_healthy_edges(
        &self,
        node: ChipCoordinates,
    ) -> Vec<(ChipCoordinates, u32, bool)> {
        let (min_c, ext_c) = self.subslice.map_or_else(
            || (ChipCoordinates::new(0, 0, 0), self.spec.mesh_bounds),
            |sub| (sub.origin, sub.bounds),
        );
        let (wx, wy, wz) = self.effective_axis_wrap();
        let mut candidates: Vec<(ChipCoordinates, u32, bool)> = Vec::with_capacity(6);

        // +X (port 0) & -X (port 1)
        if node.x + 1 < min_c.x + ext_c.x {
            candidates.push((ChipCoordinates::new(node.x + 1, node.y, node.z), 0, false));
        } else if wx {
            candidates.push((ChipCoordinates::new(min_c.x, node.y, node.z), 0, true));
        }
        if node.x > min_c.x {
            candidates.push((ChipCoordinates::new(node.x - 1, node.y, node.z), 1, false));
        } else if wx {
            candidates.push((
                ChipCoordinates::new(min_c.x + ext_c.x - 1, node.y, node.z),
                1,
                true,
            ));
        }

        // +Y (port 2) & -Y (port 3)
        if node.y + 1 < min_c.y + ext_c.y {
            candidates.push((ChipCoordinates::new(node.x, node.y + 1, node.z), 2, false));
        } else if wy {
            candidates.push((ChipCoordinates::new(node.x, min_c.y, node.z), 2, true));
        }
        if node.y > min_c.y {
            candidates.push((ChipCoordinates::new(node.x, node.y - 1, node.z), 3, false));
        } else if wy {
            candidates.push((
                ChipCoordinates::new(node.x, min_c.y + ext_c.y - 1, node.z),
                3,
                true,
            ));
        }

        // +Z (port 4) & -Z (port 5) with 3D twisted-torus shift on Z wrap
        if node.z + 1 < min_c.z + ext_c.z {
            candidates.push((ChipCoordinates::new(node.x, node.y, node.z + 1), 4, false));
        } else if wz {
            let tx = (node.x + self.spec.z_wrap_twist.0) % self.spec.mesh_bounds.x;
            let ty = (node.y + self.spec.z_wrap_twist.1) % self.spec.mesh_bounds.y;
            candidates.push((ChipCoordinates::new(tx, ty, min_c.z), 4, true));
        }
        if node.z > min_c.z {
            candidates.push((ChipCoordinates::new(node.x, node.y, node.z - 1), 5, false));
        } else if wz {
            let lx = self.spec.mesh_bounds.x;
            let ly = self.spec.mesh_bounds.y;
            let tx = (node.x + lx - (self.spec.z_wrap_twist.0 % lx)) % lx;
            let ty = (node.y + ly - (self.spec.z_wrap_twist.1 % ly)) % ly;
            candidates.push((ChipCoordinates::new(tx, ty, min_c.z + ext_c.z - 1), 5, true));
        }

        candidates
            .into_iter()
            .filter(|&(nxt, _, _)| {
                !self.faulted_chips.contains(&nxt) && !self.faulted_links.contains(&(node, nxt))
            })
            .collect()
    }

    /// Computes a deadlock-free route of [`IciRoutedHop`]s from `src` to `dst`, validating subslice clamping, bypassing faulty links/chips via Dimension-Order-prioritized BFS,
    ///
    /// and assigning Dally-Seitz dateline Virtual Channels (`VC0 -> VC1` upon crossing a wrap-around link).
    ///
    /// # Arguments
    ///
    /// * `src` - Source chip coordinates.
    /// * `dst` - Destination chip coordinates.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::IciRoutingError`] if `src` or `dst` is out-of-bounds, outside the
    /// active subslice, marked faulty, or disconnected by link faults.
    pub fn compute_deadlock_free_route(
        &self,
        src: ChipCoordinates,
        dst: ChipCoordinates,
    ) -> LibTpuResult<Vec<IciRoutedHop>> {
        let full = SubsliceWindow::new(ChipCoordinates::new(0, 0, 0), self.spec.mesh_bounds);
        let active = self.subslice.unwrap_or(full);
        if !active.contains(src) || !active.contains(dst) {
            return Err(LibTpuError::IciRoutingError {
                src_chip: self.chip_id_of(src),
                dst_chip: self.chip_id_of(dst),
                reason: format!("Endpoint outside active window ({src} -> {dst})"),
            });
        }
        if self.faulted_chips.contains(&src) || self.faulted_chips.contains(&dst) {
            return Err(LibTpuError::IciRoutingError {
                src_chip: self.chip_id_of(src),
                dst_chip: self.chip_id_of(dst),
                reason: format!("Source or destination chip marked faulty ({src} -> {dst})"),
            });
        }
        if src == dst {
            return Ok(Vec::new());
        }

        let mut queue = VecDeque::new();
        let mut visited = BTreeSet::new();
        let mut parent: BTreeMap<ChipCoordinates, (ChipCoordinates, u32, bool)> = BTreeMap::new();
        queue.push_back(src);
        visited.insert(src);

        let mut found = false;
        while let Some(cur) = queue.pop_front() {
            if cur == dst {
                found = true;
                break;
            }
            for (nxt, port, is_wrap) in self.outgoing_healthy_edges(cur) {
                if visited.insert(nxt) {
                    parent.insert(nxt, (cur, port, is_wrap));
                    queue.push_back(nxt);
                }
            }
        }
        if !found {
            return Err(LibTpuError::IciRoutingError {
                src_chip: self.chip_id_of(src),
                dst_chip: self.chip_id_of(dst),
                reason: format!("No healthy ICI route between {src} and {dst}"),
            });
        }

        let mut raw_hops = Vec::new();
        let mut cursor = dst;
        while let Some(&(prev, port, is_wrap)) = parent.get(&cursor) {
            raw_hops.push((prev, cursor, port, is_wrap));
            cursor = prev;
        }
        raw_hops.reverse();

        // Dally-Seitz dateline rule: start in VC0, switch to VC1 upon crossing any wrap-around link
        let mut current_vc = 0_u8;
        let mut hops = Vec::with_capacity(raw_hops.len());
        for (h_src, h_dst, port, is_wrap) in raw_hops {
            if is_wrap {
                current_vc = 1;
            }
            hops.push(IciRoutedHop {
                src: h_src,
                dst: h_dst,
                egress_port: port,
                virtual_channel: current_vc,
                is_wrap_around: is_wrap,
            });
        }
        Ok(hops)
    }

    /// Computes a 4-Virtual-Channel (`VirtualChannelId` `0..=3`) deadlock-free pod route across Optical Circuit Switch (`OcsCircuitSwitchId`) 2D/3D twisted-torus links
    ///
    /// (`Phase 4` §7.2).
    ///
    /// Assigns `VC0` to pre-dateline hops, `VC1` to X/Y wrap-around crossings, `VC2` to Z-axis
    /// twisted-torus OCS wrap crossings, and `VC3` to BFS wrap-link bypass reroutes when
    /// `OpticalPcsLockFlags` reports link degradation.
    ///
    /// # Arguments
    ///
    /// * `slice_id` - Enclosing [`SliceId`].
    /// * `num_hosts` - Participating [`PodHostCount`].
    /// * `ocs_switch` - Controlling [`OcsCircuitSwitchId`].
    /// * `ocs_port` - Hardware or simulated [`OpticalOcsPodTransportPort`].
    /// * `src` - Source [`MultiSlicePodCoordinate`].
    /// * `dst` - Destination [`MultiSlicePodCoordinate`].
    /// * `allow_dcn_failover` - When `false`, returns [`LibTpuError::OpticalOcsTopologyReconfigError`] if severed.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::OpticalOcsTopologyReconfigError`] when OCS link faults sever
    /// topological connectivity between `src` and `dst` and `!allow_dcn_failover`, or
    /// [`LibTpuError::IciRoutingError`] when `allow_dcn_failover` is `true` so callers trigger DCN failover.
    #[allow(clippy::too_many_arguments)]
    #[allow(clippy::too_many_lines)]
    pub fn compute_four_vc_ocs_pod_route(
        &mut self,
        slice_id: SliceId,
        num_hosts: PodHostCount,
        ocs_switch: OcsCircuitSwitchId,
        ocs_port: &mut dyn OpticalOcsPodTransportPort,
        src: MultiSlicePodCoordinate,
        dst: MultiSlicePodCoordinate,
        allow_dcn_failover: bool,
    ) -> LibTpuResult<Vec<(IciRoutedHop, VirtualChannelId)>> {
        let link_cnt = u8::try_from(self.spec.generation.ici_link_count().min(6)).unwrap_or(4);
        let req_pcs = crate::hal::OpticalPcsLockFlags::required_ready_mask();
        let mut first_broken: Option<([u16; 3], u32)> = None;

        for p_u8 in 0..link_cnt {
            let port_id = IciPortId(p_u8);
            let pcs = ocs_port.query_ocs_wrap_link_pcs_status(ocs_switch, src, port_id)?;
            if (!pcs.contains(req_pcs) || pcs.has_fault())
                && let Some((nbr, _)) = self.neighbor_along_port(src.torus_xyz, port_id)
            {
                let newly_marked = self.faulted_links.insert((src.torus_xyz, nbr));
                if newly_marked {
                    let _ = ocs_port.reconfigure_ocs_wrap_bypass(
                        ocs_switch,
                        src.torus_xyz,
                        nbr,
                        VirtualChannelId(3),
                    )?;
                }
                if first_broken.is_none() {
                    let coords16 = [
                        u16::try_from(src.torus_xyz.x).unwrap_or(u16::MAX),
                        u16::try_from(src.torus_xyz.y).unwrap_or(u16::MAX),
                        u16::try_from(src.torus_xyz.z).unwrap_or(u16::MAX),
                    ];
                    #[allow(clippy::cast_possible_truncation)]
                    let pcs_u32 = (pcs.bits() & 0xFFFF_FFFF) as u32;
                    first_broken = Some((coords16, pcs_u32));
                }
            }
        }

        let had_faults = !self.faulted_links.is_empty() || !self.faulted_chips.is_empty();
        let Ok(base_hops) = self.compute_deadlock_free_route(src.torus_xyz, dst.torus_xyz) else {
            if !allow_dcn_failover {
                let fallback_broken = (
                    [
                        u16::try_from(src.torus_xyz.x).unwrap_or(0),
                        u16::try_from(src.torus_xyz.y).unwrap_or(0),
                        u16::try_from(src.torus_xyz.z).unwrap_or(0),
                    ],
                    0_u32,
                );
                let (broken_xyz, pcs_raw) = first_broken.unwrap_or(fallback_broken);
                return Err(LibTpuError::optical_ocs_topology_reconfig_error(
                    slice_id.0,
                    num_hosts.as_u32(),
                    ocs_switch.as_u16(),
                    broken_xyz,
                    pcs_raw,
                    format!(
                        "OCS {ocs_switch} topology severed between {src} and {dst} with DCN failover disabled"
                    ),
                ));
            }
            return Err(LibTpuError::IciRoutingError {
                src_chip: self.chip_id_of(src.torus_xyz),
                dst_chip: self.chip_id_of(dst.torus_xyz),
                reason: format!(
                    "Optical route severed between {src} and {dst}; trigger DCN failover"
                ),
            });
        };

        let mut vc_hops = Vec::with_capacity(base_hops.len());
        let mut active_vc = 0_u8;
        for mut hop in base_hops {
            if had_faults {
                active_vc = active_vc.max(3);
            } else if hop.is_wrap_around {
                if hop.egress_port >= 4 {
                    active_vc = active_vc.max(2);
                } else {
                    active_vc = active_vc.max(1);
                }
            }
            hop.virtual_channel = active_vc;
            vc_hops.push((hop, VirtualChannelId(active_vc)));
        }
        Ok(vc_hops)
    }

    /// Synthesizes a complete [`IciRoutingTableProto`] across all active healthy chips in this
    /// 2D Torus or 3D Twisted-Torus slice/subslice.
    ///
    /// # Arguments
    ///
    /// * `topology_name` - Descriptive topology label (e.g., `"tpu_v7x_4x4x8_twisted"`).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::IciRoutingError`] if any active non-faulty chip pair is disconnected.
    pub fn synthesize_ici_routing_table_proto(
        &self,
        topology_name: &str,
    ) -> LibTpuResult<IciRoutingTableProto> {
        let coords = self.active_healthy_coordinates();
        let mut route_hops = Vec::new();
        for &src in &coords {
            for &dst in &coords {
                if src != dst {
                    let path = self.compute_deadlock_free_route(src, dst)?;
                    let first = path.first().copied().unwrap_or(IciRoutedHop {
                        src,
                        dst,
                        egress_port: 0,
                        virtual_channel: 0,
                        is_wrap_around: false,
                    });
                    let axis_delta = match first.egress_port {
                        0 | 2 | 4 => 1,
                        _ => -1,
                    };
                    route_hops.push(IciRouteHopProto {
                        src_chip_id: self.chip_id_of(src),
                        dst_chip_id: self.chip_id_of(dst),
                        egress_link_port: first.egress_port,
                        virtual_channel: u32::from(first.virtual_channel),
                        axis_delta,
                        is_wrap_around: first.is_wrap_around,
                    });
                }
            }
        }
        let dim = if self.spec.mesh_bounds.z > 1 { 3 } else { 2 };
        let (_, _, wz) = self.effective_axis_wrap();
        Ok(IciRoutingTableProto {
            topology_name: String::from(topology_name),
            torus_dimension: dim,
            is_twisted_torus: wz,
            route_hops,
            semaphore_pool_size: 128,
        })
    }

    /// Builds the per-chip [`SuperpodChipLocationToIciConfigProto`] unicast routing table for `src` using a single-source flat-array BFS (`O(N)` per chip,
    ///
    /// `O(N^2)` pod-wide across `1024+` chips).
    ///
    /// # Arguments
    ///
    /// * `src` - Source [`ChipCoordinates`].
    /// * `coords` - Active non-faulty mesh coordinates.
    #[allow(clippy::too_many_lines)]
    pub(super) fn build_chip_ici_config(
        &self,
        src: ChipCoordinates,
        coords: &[ChipCoordinates],
    ) -> LibTpuResult<SuperpodChipLocationToIciConfigProto> {
        let full = SubsliceWindow::new(ChipCoordinates::new(0, 0, 0), self.spec.mesh_bounds);
        let active = self.subslice.unwrap_or(full);
        let src_id = self.chip_id_of(src);
        if !active.contains(src) || self.faulted_chips.contains(&src) {
            return Err(LibTpuError::IciRoutingError {
                src_chip: src_id,
                dst_chip: src_id,
                reason: format!("Source chip {src} outside active window or marked faulty"),
            });
        }

        let mesh_cap = (self.spec.mesh_bounds.x as usize)
            .saturating_mul(self.spec.mesh_bounds.y as usize)
            .saturating_mul(self.spec.mesh_bounds.z as usize)
            .max(1);
        // `first_hops[chip_id] = Some((first_egress_port, path_crossed_any_wrap_dateline))`
        let mut first_hops: Vec<Option<(u32, bool)>> = vec![None; mesh_cap];
        let mut visited = vec![false; mesh_cap];
        let mut queue = VecDeque::with_capacity(coords.len());
        for v_src in visited.iter_mut().skip(src_id as usize).take(1) {
            *v_src = true;
        }
        queue.push_back((src, u32::MAX, false));
        while let Some((cur, root_port, crossed_wrap_so_far)) = queue.pop_front() {
            for (nxt, edge_port, edge_wrap) in self.outgoing_healthy_edges(cur) {
                let nxt_idx = self.chip_id_of(nxt) as usize;
                for v_slot in visited.iter_mut().skip(nxt_idx).take(1) {
                    if !*v_slot {
                        *v_slot = true;
                        let (first_port, first_wrap) = if root_port == u32::MAX {
                            (edge_port, edge_wrap)
                        } else {
                            (root_port, crossed_wrap_so_far)
                        };
                        for fh_slot in first_hops.iter_mut().skip(nxt_idx).take(1) {
                            *fh_slot = Some((first_port, first_wrap));
                        }
                        queue.push_back((nxt, first_port, first_wrap));
                    }
                }
            }
        }

        let mut entries = Vec::with_capacity(coords.len());
        let mut unicast_targets = Vec::with_capacity(coords.len());
        for &dst in coords {
            let dst_id = self.chip_id_of(dst);
            let target = if src == dst {
                DeepseaUnicastTargetProto {
                    target: Some(0),
                    vc_control: Some(DeepseaVirtualChannelControlProto::VcNoChange as i32),
                    is_terminal: Some(true),
                    invalid: Some(false),
                }
            } else {
                if !active.contains(dst) || self.faulted_chips.contains(&dst) {
                    return Err(LibTpuError::IciRoutingError {
                        src_chip: src_id,
                        dst_chip: dst_id,
                        reason: format!("Destination chip {dst} outside active window or faulty"),
                    });
                }
                let Some((first_port, first_is_wrap)) =
                    first_hops.get(dst_id as usize).copied().flatten()
                else {
                    return Err(LibTpuError::IciRoutingError {
                        src_chip: src_id,
                        dst_chip: dst_id,
                        reason: format!("No healthy ICI route between {src} and {dst}"),
                    });
                };
                let vc_ctrl = if first_is_wrap {
                    DeepseaVirtualChannelControlProto::VcForceHigh as i32
                } else {
                    DeepseaVirtualChannelControlProto::VcForceLow as i32
                };
                DeepseaUnicastTargetProto {
                    target: Some(first_port),
                    vc_control: Some(vc_ctrl),
                    is_terminal: Some(false),
                    invalid: Some(false),
                }
            };
            unicast_targets.push(target);
            entries.push(DeepseaRoutingEntryProto {
                unicast: Some(target),
                multicast: Vec::new(),
                table_index: Some(u64::from(dst_id)),
                invalid: Some(false),
                weighted_target: None,
            });
        }
        let rtable = DeepseaRoutingTableProto {
            entries,
            channel_merges: Vec::new(),
            table: Some(deepsea_routing_table::Table::UnicastTable(
                DeepseaUnicastRoutingTableProto {
                    unicast_targets,
                    channel_merges: Vec::new(),
                },
            )),
        };
        Ok(SuperpodChipLocationToIciConfigProto {
            chip_location: None,
            global_id: i32::try_from(self.chip_id_of(src)).ok(),
            chip_egress_routing_table: Some(rtable),
            chip_egress_next_hop_routing_table: None,
            link_next_hop_routing_tables: BTreeMap::new(),
            per_links_routing_tables: Vec::new(),
            gtc_config: None,
            single_chip_mode: Some(coords.len() == 1),
            links: vec![0, 1, 2, 3, 4, 5],
            coordinate: Some(SuperpodChipCoordinateProto {
                coordinates: vec![i64::from(src.x), i64::from(src.y), i64::from(src.z)],
            }),
        })
    }

    /// Synthesizes the `superpod.routing.proto.IciNetworkConfig` protobuf.
    ///
    /// Populates `ToroidalTopology`, `Faults`, and per-chip `accel_ssw.deepsea.proto.RoutingTable`
    /// unicast VC control tables.
    ///
    /// # Arguments
    ///
    /// * `network_id` - Unique slice network identifier string.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::IciRoutingError`] if any healthy chip pair is disconnected.
    pub fn synthesize_superpod_ici_network_config(
        &self,
        network_id: &str,
    ) -> LibTpuResult<SuperpodIciNetworkConfigProto> {
        let coords = self.active_healthy_coordinates();
        let (wx, wy, wz) = self.effective_axis_wrap();
        let faulty_vertices = self
            .faulted_chips
            .iter()
            .map(|c| SuperpodChipCoordinateProto {
                coordinates: vec![i64::from(c.x), i64::from(c.y), i64::from(c.z)],
            })
            .collect();
        let faulty_links = self
            .faulted_links
            .iter()
            .map(|(s, d)| superpod_toroidal_topology::IciLink {
                src: Some(SuperpodChipCoordinateProto {
                    coordinates: vec![i64::from(s.x), i64::from(s.y), i64::from(s.z)],
                }),
                dest: Some(SuperpodChipCoordinateProto {
                    coordinates: vec![i64::from(d.x), i64::from(d.y), i64::from(d.z)],
                }),
                direction: None,
            })
            .collect();

        let toroidal = SuperpodToroidalTopologyProto {
            x_dimension: Some(i64::from(self.spec.mesh_bounds.x)),
            y_dimension: Some(i64::from(self.spec.mesh_bounds.y)),
            z_dimension: Some(i64::from(self.spec.mesh_bounds.z)),
            x_wrapping: Some(wx),
            y_wrapping: Some(wy),
            z_wrapping: Some(wz),
            twisted_torus_shape: Some(self.spec.twisted_shape as i32),
            faults: Some(superpod_toroidal_topology::Faults {
                faulty_vertices,
                faulty_links,
            }),
            ..SuperpodToroidalTopologyProto::default()
        };

        let mut configs = Vec::with_capacity(coords.len());
        for &src in &coords {
            configs.push(self.build_chip_ici_config(src, &coords)?);
        }

        Ok(SuperpodIciNetworkConfigProto {
            num_machines: Some(i32::try_from((coords.len() / 4).max(1)).unwrap_or(1)),
            topology: Some(SuperpodTopologyProto {
                topology_type: Some(superpod_topology::TopologyType::ToroidalTopology(toroidal)),
            }),
            expected_links: Vec::new(),
            network_id: Some(String::from(network_id)),
            is_static_slice: Some(self.subslice.is_none()),
            wait_for_data_link_up_timeout: None,
            clear_wait_timeout: None,
            wait_for_gtc_reset_timeout: None,
            configs,
            deferred_programming: Some(false),
            compressed_configs: Vec::new(),
            chips_to_reset: Vec::new(),
            allow_softslicing: Some(true),
            dense_sparse_mapping: None,
        })
    }

    /// Lists all active non-faulty chip coordinates within `self.subslice` (or the full mesh).
    #[must_use]
    pub fn active_healthy_coordinates(&self) -> Vec<ChipCoordinates> {
        let full = SubsliceWindow::new(ChipCoordinates::new(0, 0, 0), self.spec.mesh_bounds);
        let win = self.subslice.unwrap_or(full);
        let mut out = Vec::new();
        for z in win.origin.z..(win.origin.z + win.bounds.z) {
            for y in win.origin.y..(win.origin.y + win.bounds.y) {
                for x in win.origin.x..(win.origin.x + win.bounds.x) {
                    let c = ChipCoordinates::new(x, y, z);
                    if !self.faulted_chips.contains(&c) {
                        out.push(c);
                    }
                }
            }
        }
        out
    }

    /// Resolves the 1-hop physical neighbor `(neighbor_coord, is_wrap_around)` reachable from `node`
    /// along `port` (`0..=5` = `+X, -X, +Y, -Y, +Z, -Z`), ignoring current fault masks.
    ///
    /// # Arguments
    ///
    /// * `node` - Source [`ChipCoordinates`] vertex.
    /// * `port` - Physical egress [`IciPortId`] (`0..=5`).
    #[must_use]
    pub fn neighbor_along_port(
        &self,
        node: ChipCoordinates,
        port: IciPortId,
    ) -> Option<(ChipCoordinates, bool)> {
        let (min_c, ext_c) = self.subslice.map_or_else(
            || (ChipCoordinates::new(0, 0, 0), self.spec.mesh_bounds),
            |sub| (sub.origin, sub.bounds),
        );
        let (wx, wy, wz) = self.effective_axis_wrap();
        match port.0 {
            0 => {
                if node.x + 1 < min_c.x + ext_c.x {
                    Some((ChipCoordinates::new(node.x + 1, node.y, node.z), false))
                } else if wx {
                    Some((ChipCoordinates::new(min_c.x, node.y, node.z), true))
                } else {
                    None
                }
            }
            1 => {
                if node.x > min_c.x {
                    Some((ChipCoordinates::new(node.x - 1, node.y, node.z), false))
                } else if wx {
                    Some((
                        ChipCoordinates::new(min_c.x + ext_c.x - 1, node.y, node.z),
                        true,
                    ))
                } else {
                    None
                }
            }
            2 => {
                if node.y + 1 < min_c.y + ext_c.y {
                    Some((ChipCoordinates::new(node.x, node.y + 1, node.z), false))
                } else if wy {
                    Some((ChipCoordinates::new(node.x, min_c.y, node.z), true))
                } else {
                    None
                }
            }
            3 => {
                if node.y > min_c.y {
                    Some((ChipCoordinates::new(node.x, node.y - 1, node.z), false))
                } else if wy {
                    Some((
                        ChipCoordinates::new(node.x, min_c.y + ext_c.y - 1, node.z),
                        true,
                    ))
                } else {
                    None
                }
            }
            4 => {
                if node.z + 1 < min_c.z + ext_c.z {
                    Some((ChipCoordinates::new(node.x, node.y, node.z + 1), false))
                } else if wz {
                    let tx = (node.x + self.spec.z_wrap_twist.0) % self.spec.mesh_bounds.x;
                    let ty = (node.y + self.spec.z_wrap_twist.1) % self.spec.mesh_bounds.y;
                    Some((ChipCoordinates::new(tx, ty, min_c.z), true))
                } else {
                    None
                }
            }
            5 => {
                if node.z > min_c.z {
                    Some((ChipCoordinates::new(node.x, node.y, node.z - 1), false))
                } else if wz {
                    let lx = self.spec.mesh_bounds.x;
                    let ly = self.spec.mesh_bounds.y;
                    let tx = (node.x + lx - (self.spec.z_wrap_twist.0 % lx)) % lx;
                    let ty = (node.y + ly - (self.spec.z_wrap_twist.1 % ly)) % ly;
                    Some((ChipCoordinates::new(tx, ty, min_c.z + ext_c.z - 1), true))
                } else {
                    None
                }
            }
            _ => None,
        }
    }

    /// Synthesizes the `DeepseaRoutingTableProto` (`DeepseaUnicastRoutingTableProto` + `VC0`/`VC1` dateline [`DeepseaVirtualChannelControlProto`]) for `local_coord` and
    ///
    /// encodes 64-bit [`IciSwitchCsrWord`] entries ready to program into BAR2 ICI switch CSRs.
    ///
    /// # Arguments
    ///
    /// * `local_coord` - Local chip's 3D torus coordinates.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::IciRoutingError`] if any active healthy peer is unreachable from `local_coord`.
    pub fn encode_hardware_switch_csr_table(
        &self,
        local_coord: ChipCoordinates,
    ) -> LibTpuResult<(DeepseaRoutingTableProto, Vec<IciSwitchCsrWord>)> {
        let coords = self.active_healthy_coordinates();
        let chip_cfg = self.build_chip_ici_config(local_coord, &coords)?;
        let rtable = chip_cfg.chip_egress_routing_table.unwrap_or_default();
        let mut csr_words = Vec::with_capacity(rtable.entries.len());
        for entry in &rtable.entries {
            let dst_id = u32::try_from(entry.table_index.unwrap_or(0)).unwrap_or(0);
            let target = entry.unicast.unwrap_or(DeepseaUnicastTargetProto {
                target: Some(0),
                vc_control: Some(DeepseaVirtualChannelControlProto::VcNoChange as i32),
                is_terminal: Some(true),
                invalid: Some(true),
            });
            csr_words.push(IciSwitchCsrWord::pack(dst_id, &target));
        }
        Ok((rtable, csr_words))
    }

    /// Ingests per-port optical [`IciPortHealthTelemetry`] samples for `chip_coord`,
    ///
    /// updating `self.faulted_links` for live BFS fault-bypass re-routing and returning the count of newly faulted links.
    ///
    /// # Arguments
    ///
    /// * `chip_coord` - Sampled chip's 3D torus coordinates.
    /// * `samples` - Slice of per-port [`IciPortHealthTelemetry`] snapshots.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::IciOpticalLinkError`] if fatal link faults isolate `chip_coord`
    /// completely from a multi-chip fabric.
    pub fn ingest_port_health_telemetry(
        &mut self,
        chip_coord: ChipCoordinates,
        samples: &[IciPortHealthTelemetry],
    ) -> LibTpuResult<usize> {
        let required_lock = IciLinkHealthFlags::PCS_ALIGN_LOCKED
            | IciLinkHealthFlags::FEC_SYNCED
            | IciLinkHealthFlags::LLR_CREDITS_READY;
        let mut newly_faulted = 0_usize;
        let mut first_fatal: Option<(u32, u64)> = None;

        for sample in samples {
            if let Some((neighbor, _)) = self.neighbor_along_port(chip_coord, sample.port_id) {
                let link_degraded = sample.health_flags.has_fatal_fault()
                    || !sample.health_flags.contains(required_lock)
                    || sample.fec_symbol_errors >= 1_000_000;
                if link_degraded {
                    if self.faulted_links.insert((chip_coord, neighbor)) {
                        newly_faulted = newly_faulted.saturating_add(1);
                    }
                    if first_fatal.is_none() && sample.health_flags.has_fatal_fault() {
                        first_fatal =
                            Some((u32::from(sample.port_id.0), sample.health_flags.bits()));
                    }
                } else {
                    self.faulted_links.remove(&(chip_coord, neighbor));
                }
            }
        }

        let active_peers = self.active_healthy_coordinates();
        if active_peers.len() > 1
            && self.outgoing_healthy_edges(chip_coord).is_empty()
            && let Some((port_index, link_status_csr)) = first_fatal
        {
            return Err(LibTpuError::IciOpticalLinkError {
                chip_id: self.chip_id_of(chip_coord),
                port_index,
                link_status_csr,
                reason: format!(
                    "All outgoing optical ICI links from chip {chip_coord} faulted, isolating node"
                ),
            });
        }
        Ok(newly_faulted)
    }
}

/// `IciSwitchCsrWord`, port telemetry, and 29-dtype `IciCollectiveEngine` schedules.
///
mod collective_ring_engine;
pub use self::collective_ring_engine::*;
/// Pipelined compute/collective overlap, optical RDMA rings, and OCS pod schedules.
///
mod optical_rdma_ocs_ports;
pub use self::optical_rdma_ocs_ports::*;
/// Pipelined `8 MiB`–`16 MiB` `PodCollectiveChunkSizeBytes` bidirectional optical ring streaming.
///
pub mod pipelined_pod_chunks;
pub use self::pipelined_pod_chunks::*;

/// Unit tests for 2D/3D twisted-torus ICI routing, link health, and OCS pod error paths.
///
#[cfg(test)]
#[allow(clippy::indexing_slicing)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests;
