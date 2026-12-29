//! `libtpu==0.0.55` `TpuPlatformConfig` builder (`num_compute_nodes` tag `5` & `host_dimensions` tag `6`).

use libtpu_core::config::global_init_config;
use libtpu_core::hal::TopologySpec;
use libtpu_core::proto::{SliceConfigProto, TpuPlatformConfigProto};
use libtpu_core::types::{TpuGeneration, TpuPlatformHostDimensions};

/// Constructs the canonical `0.0.55` [`TpuPlatformConfigProto`] (`pjrt.tpu_topology_extension.TpuPlatformConfig`).
///
/// Populates `num_compute_nodes` (`tag 5`) and `host_dimensions` (`tag 6`) from `spec` (or active global config).
///
/// # Arguments
///
/// * `spec` - Optional [`TopologySpec`] from a live [`crate::pjrt_types::PJRT_TopologyDescription`].
#[must_use]
pub fn build_default_tpu_platform_config_proto(
    spec: Option<&TopologySpec>,
) -> TpuPlatformConfigProto {
    let (generation, chip_bounds, host_bounds, chips_per_host) = spec.map_or_else(
        || {
            let cfg = global_init_config();
            (
                cfg.generation,
                cfg.chips_per_host_bounds,
                cfg.host_bounds,
                cfg.chips_per_host(),
            )
        },
        |s| (s.generation, s.chip_bounds, s.host_bounds, s.chips_per_host),
    );
    let hb = [
        host_bounds.x.max(1),
        host_bounds.y.max(1),
        host_bounds.z.max(1),
    ];
    let host_dims =
        TpuPlatformHostDimensions::from_host_bounds(hb).unwrap_or(TpuPlatformHostDimensions {
            num_compute_nodes: 1,
            host_bounds: [1, 1, 1],
        });
    let cx = i32::try_from(chip_bounds.x.max(1)).unwrap_or(1);
    let cy = i32::try_from(chip_bounds.y.max(1)).unwrap_or(1);
    let cz = i32::try_from(chip_bounds.z.max(1)).unwrap_or(1);
    let wraps = if cz > 1 {
        vec![cx >= 4, cy >= 4, cz >= 4]
    } else {
        vec![cx >= 4, cy >= 4]
    };
    let dims = if cz > 1 {
        vec![cx, cy, cz]
    } else {
        vec![cx, cy]
    };
    let platform_type_name = match generation {
        TpuGeneration::V2 => "jellyfish",
        TpuGeneration::V3 => "dragonfish",
        TpuGeneration::V4 => "pufferfish",
        TpuGeneration::V4Lite => "pufferfish_lite",
        TpuGeneration::V5e => "viperlite",
        TpuGeneration::V5p => "viperfish",
        TpuGeneration::V6e => "ghostlite",
        TpuGeneration::V7x => "6acc60406",
    };
    TpuPlatformConfigProto {
        platform_type_name: String::from(platform_type_name),
        slice_configs: vec![SliceConfigProto {
            name: format!("{generation}_{cx}x{cy}x{cz}"),
            dimensions: dims,
            wraps,
            twist: matches!(
                generation,
                TpuGeneration::V4 | TpuGeneration::V5p | TpuGeneration::V7x
            ) && cz >= 4,
        }],
        num_chips_per_tray: i64::from(chips_per_host.max(1)),
        num_trays: i64::from(host_dims.num_compute_nodes),
        num_compute_nodes: i64::from(host_dims.num_compute_nodes),
        host_dimensions: host_dims
            .host_bounds
            .into_iter()
            .map(|d| i32::try_from(d).unwrap_or(1))
            .collect(),
    }
}

#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    //! Unit tests for `0.0.55` `build_default_tpu_platform_config_proto` (`num_compute_nodes` & `host_dimensions`).

    use super::*;
    use libtpu_core::types::ChipCoordinates;

    /// Verifies `build_default_tpu_platform_config_proto` across all 8 TPU generations and 2D/3D meshes.
    #[test]
    fn test_build_default_tpu_platform_config_proto_v055_fields() {
        let default_cfg = build_default_tpu_platform_config_proto(None);
        assert!(default_cfg.num_compute_nodes >= 1);
        assert_eq!(default_cfg.host_dimensions.len(), 3);

        for (tpu_gen, c_bounds, h_bounds, expected_nodes) in [
            (
                TpuGeneration::V2,
                ChipCoordinates::new(2, 2, 1),
                ChipCoordinates::new(1, 1, 1),
                1_i64,
            ),
            (
                TpuGeneration::V3,
                ChipCoordinates::new(4, 4, 1),
                ChipCoordinates::new(2, 1, 1),
                2_i64,
            ),
            (
                TpuGeneration::V4,
                ChipCoordinates::new(4, 4, 4),
                ChipCoordinates::new(2, 2, 4),
                16_i64,
            ),
            (
                TpuGeneration::V4Lite,
                ChipCoordinates::new(2, 2, 1),
                ChipCoordinates::new(1, 1, 1),
                1_i64,
            ),
            (
                TpuGeneration::V5e,
                ChipCoordinates::new(4, 4, 1),
                ChipCoordinates::new(2, 2, 1),
                4_i64,
            ),
            (
                TpuGeneration::V5p,
                ChipCoordinates::new(4, 4, 4),
                ChipCoordinates::new(2, 2, 4),
                16_i64,
            ),
            (
                TpuGeneration::V6e,
                ChipCoordinates::new(4, 4, 1),
                ChipCoordinates::new(2, 2, 1),
                4_i64,
            ),
            (
                TpuGeneration::V7x,
                ChipCoordinates::new(4, 4, 4),
                ChipCoordinates::new(2, 2, 4),
                16_i64,
            ),
        ] {
            let spec = TopologySpec {
                platform_name: String::from("tpu"),
                platform_version: String::from("0.0.55"),
                generation: tpu_gen,
                chip_bounds: c_bounds,
                host_bounds: h_bounds,
                chips_per_host: 4,
                devices: Vec::new(),
            };
            let pb = build_default_tpu_platform_config_proto(Some(&spec));
            assert_eq!(pb.num_compute_nodes, expected_nodes);
            assert_eq!(
                pb.host_dimensions,
                vec![
                    i32::try_from(h_bounds.x).unwrap_or(1),
                    i32::try_from(h_bounds.y).unwrap_or(1),
                    i32::try_from(h_bounds.z).unwrap_or(1),
                ]
            );
            assert_eq!(pb.num_chips_per_tray, 4);
            assert_eq!(pb.slice_configs.len(), 1);
        }
    }
}
