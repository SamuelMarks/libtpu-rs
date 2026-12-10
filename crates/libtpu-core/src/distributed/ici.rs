//! Deadlock-free 2D Torus (`v2`/`v3`/`v5e`/`v6e`) and 3D Twisted-Torus (`v4`/`v5p`/`v7x`)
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
//!   across all 29 [`ElementType`]s for `AllReduce`, `ReduceScatter`, `AllGather`, `AllToAll`,
//!   `CollectivePermute`, and `RaggedAllToAll`.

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
    RemoteSyncFlagTarget, SyncFlagId, SyncFlagIndex, TpuGeneration, VirtualChannelId,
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
    fn outgoing_healthy_edges(&self, node: ChipCoordinates) -> Vec<(ChipCoordinates, u32, bool)> {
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

    /// Computes a deadlock-free route of [`IciRoutedHop`]s from `src` to `dst`, validating subslice
    /// clamping, bypassing faulty links/chips via Dimension-Order-prioritized BFS, and assigning
    /// Dally-Seitz dateline Virtual Channels (`VC0 -> VC1` upon crossing a wrap-around link).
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

    /// Builds the per-chip [`SuperpodChipLocationToIciConfigProto`] unicast routing table for `src`.
    ///
    /// # Arguments
    ///
    /// * `src` - Source [`ChipCoordinates`].
    /// * `coords` - Active non-faulty mesh coordinates.
    fn build_chip_ici_config(
        &self,
        src: ChipCoordinates,
        coords: &[ChipCoordinates],
    ) -> LibTpuResult<SuperpodChipLocationToIciConfigProto> {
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
                let hops = self.compute_deadlock_free_route(src, dst)?;
                let first_port = hops.first().map_or(0, |h| h.egress_port);
                let vc_ctrl = if hops.first().is_some_and(|h| h.virtual_channel > 0) {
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

    /// Synthesizes the `DeepseaRoutingTableProto` (`DeepseaUnicastRoutingTableProto` + `VC0`/`VC1`
    /// dateline [`DeepseaVirtualChannelControlProto`]) for `local_coord` and encodes 64-bit
    /// [`IciSwitchCsrWord`] entries ready to program into BAR2 ICI switch CSRs.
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

    /// Ingests per-port optical [`IciPortHealthTelemetry`] samples for `chip_coord`, updating
    /// `self.faulted_links` for live BFS fault-bypass re-routing and returning the count of
    /// newly faulted links.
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

    /// Combines two raw tensor byte buffers `lhs` and `rhs` element-by-element across all **29**
    /// [`ElementType`]s (`Invalid`, `Token`, `Tuple`, `Pred`, `S2`/`U2`, `S4`/`U4`, `S8`..`S64`,
    /// `U8`..`U64`, `C64`, `C128`, `F16`, `Bf16`, `F32`, `F64`, `F8*`, `F4E2M1Fn`, `F8E8M0Fnu`).
    ///
    /// # Arguments
    ///
    /// * `lhs` - Left packed tensor bytes.
    /// * `rhs` - Right packed tensor bytes.
    /// * `elem_type` - Tensor [`ElementType`].
    /// * `op` - [`CollectiveReductionOp`] combiner (`Sum`, `Product`, `Min`, `Max`).
    #[must_use]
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
    fn reduce_pair_s32_native(lhs: &[u8], rhs: &[u8], op: CollectiveReductionOp) -> Vec<u8> {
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
    fn reduce_pair_u32_native(lhs: &[u8], rhs: &[u8], op: CollectiveReductionOp) -> Vec<u8> {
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
    fn reduce_pair_f32_native(lhs: &[u8], rhs: &[u8], op: CollectiveReductionOp) -> Vec<u8> {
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
    fn reduce_pair_bf16_native(lhs: &[u8], rhs: &[u8], op: CollectiveReductionOp) -> Vec<u8> {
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
    fn reduce_complex_f32(lhs: &[u8], rhs: &[u8], op: CollectiveReductionOp) -> Vec<u8> {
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
    fn reduce_complex_f64(lhs: &[u8], rhs: &[u8], op: CollectiveReductionOp) -> Vec<u8> {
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

    /// Splits a packed byte buffer of `elem_type` into `num_shards` equal logical shards (handling
    /// sub-byte `S2`/`U2`/`S4`/`U4`/`F4E2M1Fn` via element unpacking as well as byte-aligned types).
    ///
    /// # Arguments
    ///
    /// * `buf` - Packed input tensor byte buffer.
    /// * `elem_type` - [`ElementType`] of elements in `buf`.
    /// * `num_shards` - Number of equal logical shards to split `buf` into.
    fn split_packed_shards(buf: &[u8], elem_type: ElementType, num_shards: usize) -> Vec<Vec<u8>> {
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
    fn concat_packed_shards(shards: &[Vec<u8>], elem_type: ElementType) -> Vec<u8> {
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

    /// Executes `ReduceScatter` across all 29 [`ElementType`]s, reducing `replica_buffers` and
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

    /// Executes `AllGather` across all 29 [`ElementType`]s, concatenating all replica shards.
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

    /// Executes `AllToAll` across all 29 [`ElementType`]s, splitting each replica's buffer into `N`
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

    /// Executes variable-length `RaggedAllToAll` across all 29 [`ElementType`]s.
    ///
    /// # Arguments
    ///
    /// * `replica_buffers` - Input tensor byte buffers per replica.
    /// * `elem_type` - Tensor [`ElementType`].
    /// * `input_offsets` - Per-source element start offsets `[N][N]`.
    /// * `send_sizes` - Per-source element counts `[N][N]`.
    /// * `output_offsets` - Per-destination element start offsets `[N][N]`.
    #[must_use]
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
            return crate::distributed::CollectiveRuntimeEngine::execute_ragged_all_to_all(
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

    /// Emits a generation-specific hardware [`IciOpticalRdmaRingProgram`] (`PufferfishOpticalDmaDescriptor` +
    /// [`AsyncDmaSlot`] VLIW bundles) executing direct HBM-to-HBM RDMA transfers across optical ICI ports
    /// (`+X, -X, +Y, -Y, +Z, -Z`) synchronized via hardware `SyncFlag` barriers without host-CPU staging.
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

    /// Lowers an intra-host or multi-host collective (`AllReduce`, `ReduceScatter`, `AllGather`,
    /// `AllToAll`, `CollectivePermute`, `RaggedAllToAll`) into pipelined HBM-to-HBM `AsyncDmaSlot`
    /// peer-IOVA (`dma-buf` / `VFIO` P2P) ring descriptors synchronized via remote `BAR0_CSR_SYNC_FLAG_BASE`
    /// (`RemoteSyncFlagTarget`) atomic increments.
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
}

/// Single peer-IOVA (`dma-buf` / `VFIO` P2P) HBM-to-HBM ring step descriptor (`IciP2pRingChunkDescriptor`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IciP2pRingChunkDescriptor {
    /// Monotonic ICI ring collective epoch identifier.
    pub ring_epoch: IciRingEpochId,
    /// Zero-based ring phase step ordinal.
    pub step_index: u32,
    /// `false` during `ReduceScatter` VPU accumulation steps, `true` during `AllGather` / P2P broadcast steps.
    pub is_all_gather_phase: bool,
    /// Source [`ChipId`] pushing this chunk.
    pub src_chip: ChipId,
    /// Destination peer [`ChipId`] receiving this chunk in HBM.
    pub dst_chip: ChipId,
    /// Target peer HBM / `dma-buf` IOVA (`base + chunk_offset_bytes`).
    pub peer_dmabuf_iova: u64,
    /// Intra-tensor byte offset of this ring chunk.
    pub chunk_offset_bytes: u64,
    /// Byte length of this ring chunk.
    pub chunk_len_bytes: u64,
    /// VPU in-flight reduction combiner (`Sum`, `Product`, `Min`, `Max`).
    pub reduction_op: CollectiveReductionOp,
    /// Remote `BAR0_CSR_SYNC_FLAG_BASE` atomic completion target (`RemoteSyncFlagTarget`).
    pub remote_sync_target: RemoteSyncFlagTarget,
}

/// Complete pipelined `N - 1` `ReduceScatter` + `N - 1` `AllGather` hardware ICI ring schedule
/// (`IciHardwareRingSchedule`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IciHardwareRingSchedule {
    /// Collective operation kind (`AllReduce`, `ReduceScatter`, `AllGather`, `AllToAll`, `CollectivePermute`, `RaggedAllToAll`).
    pub collective_kind: IciHardwareCollectiveKind,
    /// Monotonic collective epoch ID.
    pub ring_epoch: IciRingEpochId,
    /// Number of pipelined `ReduceScatter` steps (`N - 1` for `AllReduce` and `ReduceScatter`).
    pub reduce_scatter_steps: u32,
    /// Number of pipelined `AllGather` / P2P steps (`N - 1` for `AllReduce` / `AllGather` / `AllToAll`).
    pub all_gather_steps: u32,
    /// Per-step peer-IOVA HBM-to-HBM DMA descriptors with remote `SyncFlag` targets.
    pub chunk_descriptors: Vec<IciP2pRingChunkDescriptor>,
    /// Encoded BAR2 `AsyncDmaSlot` VLIW ring program.
    pub rdma_program: IciOpticalRdmaRingProgram,
}

#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use super::*;

    #[test]
    #[allow(clippy::too_many_lines)]
    fn test_neighbor_along_port_wraps_subslice_and_health_edge_cases() -> LibTpuResult<()> {
        let mut router_3d =
            DeadlockFreeIciRouter::new(TpuGeneration::V7x, ChipCoordinates::new(4, 4, 4));
        // +X wrap at x = 3 and -X interior at x = 2
        assert_eq!(
            router_3d.neighbor_along_port(ChipCoordinates::new(3, 1, 1), IciPortId(0)),
            Some((ChipCoordinates::new(0, 1, 1), true))
        );
        assert_eq!(
            router_3d.neighbor_along_port(ChipCoordinates::new(2, 1, 1), IciPortId(1)),
            Some((ChipCoordinates::new(1, 1, 1), false))
        );
        // +Y wrap at y = 3 and -Y interior at y = 2
        assert_eq!(
            router_3d.neighbor_along_port(ChipCoordinates::new(1, 3, 1), IciPortId(2)),
            Some((ChipCoordinates::new(1, 0, 1), true))
        );
        assert_eq!(
            router_3d.neighbor_along_port(ChipCoordinates::new(1, 2, 1), IciPortId(3)),
            Some((ChipCoordinates::new(1, 1, 1), false))
        );
        // +Z twisted wrap at z = 3 and -Z interior at z = 2
        let z_wrap = router_3d.neighbor_along_port(ChipCoordinates::new(1, 1, 3), IciPortId(4));
        assert!(z_wrap.is_some_and(|(_, is_wrap)| is_wrap));
        assert_eq!(
            router_3d.neighbor_along_port(ChipCoordinates::new(1, 1, 2), IciPortId(5)),
            Some((ChipCoordinates::new(1, 1, 1), false))
        );

        // Subslice neighbor lookup covering `|sub| (sub.origin, sub.bounds)`
        router_3d.set_subslice_window(SubsliceWindow::new(
            ChipCoordinates::new(1, 1, 1),
            ChipCoordinates::new(2, 2, 2),
        ))?;
        assert_eq!(
            router_3d.neighbor_along_port(ChipCoordinates::new(1, 1, 1), IciPortId(0)),
            Some((ChipCoordinates::new(2, 1, 1), false))
        );

        // 2-chip router where port 0 loses lock (non-fatal flags) twice:
        // covers `!contains(required_lock)`, duplicate `faulted_links.insert == false`,
        // and `outgoing_healthy_edges.is_empty() && first_fatal.is_none()`.
        let mut two_chip =
            DeadlockFreeIciRouter::new(TpuGeneration::V4, ChipCoordinates::new(2, 1, 1));
        let unlocked_sample = IciPortHealthTelemetry {
            port_id: IciPortId(0),
            health_flags: IciLinkHealthFlags::empty(),
            fec_symbol_errors: 0,
            credit_stall_cycles: 0,
        };
        let newly = two_chip.ingest_port_health_telemetry(
            ChipCoordinates::new(0, 0, 0),
            &[unlocked_sample, unlocked_sample],
        )?;
        assert_eq!(newly, 1);

        // Single-chip router (`active_peers.len() == 1`)
        let mut single_chip =
            DeadlockFreeIciRouter::new(TpuGeneration::V4, ChipCoordinates::new(1, 1, 1));
        assert_eq!(
            single_chip.ingest_port_health_telemetry(ChipCoordinates::new(0, 0, 0), &[])?,
            0
        );

        // Optical RDMA collective program error on out-of-range rank + single-rank (`n == 1`) fallback
        assert!(
            IciCollectiveEngine::emit_optical_rdma_collective_program(
                &single_chip,
                IciHardwareCollectiveKind::AllGather,
                CollectiveReductionOp::Sum,
                0,
                &[],
                SyncFlagId(1),
            )
            .is_err()
        );
        let single_prog = IciCollectiveEngine::emit_optical_rdma_collective_program(
            &single_chip,
            IciHardwareCollectiveKind::ReduceScatter,
            CollectiveReductionOp::Sum,
            0,
            &[ChipCoordinates::new(0, 0, 0)],
            SyncFlagId(1),
        )?;
        assert_eq!(single_prog.bundles.len(), 1);

        // Exercise `build_hardware_ring_schedule` across 4-chip mesh (`AllReduce` 3+3, `ReduceScatter`,
        // `AllGather`, `AllToAll`, `CollectivePermute`, `RaggedAllToAll`), single-rank, and all fault branches
        let router_4 =
            DeadlockFreeIciRouter::new(TpuGeneration::V5e, ChipCoordinates::new(2, 2, 1));
        let coords_4 = [
            ChipCoordinates::new(0, 0, 0),
            ChipCoordinates::new(1, 0, 0),
            ChipCoordinates::new(1, 1, 0),
            ChipCoordinates::new(0, 1, 0),
        ];
        let iovas_4 = [0x1000_0000_u64, 0x2000_0000, 0x3000_0000, 0x4000_0000];
        for kind in [
            IciHardwareCollectiveKind::AllReduce,
            IciHardwareCollectiveKind::ReduceScatter,
            IciHardwareCollectiveKind::AllGather,
            IciHardwareCollectiveKind::AllToAll,
            IciHardwareCollectiveKind::CollectivePermute,
            IciHardwareCollectiveKind::RaggedAllToAll,
        ] {
            let sched = IciCollectiveEngine::build_hardware_ring_schedule(
                &router_4,
                kind,
                CollectiveReductionOp::Sum,
                IciRingEpochId(1),
                0,
                &coords_4,
                &iovas_4,
                65_536,
                SyncFlagId(4),
                0,
                false,
            )?;
            if kind == IciHardwareCollectiveKind::AllReduce {
                assert_eq!(sched.reduce_scatter_steps, 3);
                assert_eq!(sched.all_gather_steps, 3);
                assert_eq!(sched.chunk_descriptors.len(), 6);
            }
        }
        let single_sched = IciCollectiveEngine::build_hardware_ring_schedule(
            &single_chip,
            IciHardwareCollectiveKind::AllReduce,
            CollectiveReductionOp::Max,
            IciRingEpochId(2),
            0,
            &[ChipCoordinates::new(0, 0, 0)],
            &[0x1000_0000],
            1024,
            SyncFlagId(1),
            0,
            false,
        )?;
        assert_eq!(single_sched.chunk_descriptors.len(), 1);
        assert!(matches!(
            IciCollectiveEngine::build_hardware_ring_schedule(
                &router_4,
                IciHardwareCollectiveKind::AllReduce,
                CollectiveReductionOp::Sum,
                IciRingEpochId(3),
                9,
                &coords_4,
                &iovas_4,
                4096,
                SyncFlagId(1),
                0,
                false,
            ),
            Err(LibTpuError::IciHardwareRingCollectiveError(_))
        ));
        assert!(matches!(
            IciCollectiveEngine::build_hardware_ring_schedule(
                &router_4,
                IciHardwareCollectiveKind::AllReduce,
                CollectiveReductionOp::Sum,
                IciRingEpochId(3),
                0,
                &[],
                &[],
                4096,
                SyncFlagId(1),
                0,
                false,
            ),
            Err(LibTpuError::IciHardwareRingCollectiveError(_))
        ));
        assert!(matches!(
            IciCollectiveEngine::build_hardware_ring_schedule(
                &router_4,
                IciHardwareCollectiveKind::AllReduce,
                CollectiveReductionOp::Sum,
                IciRingEpochId(3),
                0,
                &coords_4,
                &[0x1000],
                4096,
                SyncFlagId(1),
                0,
                false,
            ),
            Err(LibTpuError::IciHardwareRingCollectiveError(_))
        ));
        assert!(matches!(
            IciCollectiveEngine::build_hardware_ring_schedule(
                &router_4,
                IciHardwareCollectiveKind::AllReduce,
                CollectiveReductionOp::Min,
                IciRingEpochId(4),
                0,
                &coords_4,
                &iovas_4,
                4096,
                SyncFlagId(1),
                0xDEAD,
                false,
            ),
            Err(LibTpuError::IciHardwareRingCollectiveError(_))
        ));
        assert!(matches!(
            IciCollectiveEngine::build_hardware_ring_schedule(
                &router_4,
                IciHardwareCollectiveKind::AllReduce,
                CollectiveReductionOp::Product,
                IciRingEpochId(5),
                0,
                &coords_4,
                &iovas_4,
                4096,
                SyncFlagId(1),
                0,
                true,
            ),
            Err(LibTpuError::IciHardwareRingCollectiveError(_))
        ));
        Ok(())
    }
}
