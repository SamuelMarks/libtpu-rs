//! [`OrbaxOcdbtHeaderParser`] and [`OrbaxOcdbtP2pLoaderPort`] Zarr v3 B-tree P2P checkpoint loader.

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

/// Validated metadata entry for a Zarr v3 array inside an `Orbax` `manifest.ocdbt` shard
/// (`OrbaxOcdbtArrayEntry`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OrbaxOcdbtArrayEntry {
    /// Zarr v3 array key inside the OCDBT manifest.
    pub array_key: String,
    /// Decoded [`ElementType`] (`BF16`, `F32`, `F8E4M3Fn`, `F4E2M1Fn`, etc.).
    pub element_type: ElementType,
    /// Logical tensor dimensions.
    pub dims: Vec<i64>,
    /// Validated 2D Zarr v3 chunk grid shape.
    pub chunk_grid: ZarrV3ChunkGridShape,
    /// Ordered non-overlapping [`OcdbtChunkByteSpan`] leaf extents relative to `data_section_offset`.
    pub chunks: Vec<OcdbtChunkByteSpan>,
    /// Contiguous relative `[start, end)` byte span across coalesced chunks.
    pub contiguous_span: OcdbtChunkByteSpan,
}

/// Parsed and validated `Orbax` (`OCDBT` B-tree + Zarr v3) checkpoint manifest (`OrbaxOcdbtCheckpointManifest`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OrbaxOcdbtCheckpointManifest {
    /// Validated B-tree root node byte offset (`OcdbtBtreeRootOffset`).
    pub btree_root_offset: OcdbtBtreeRootOffset,
    /// Absolute byte offset where raw Zarr v3 chunk payloads begin (`16 + manifest_json_len`).
    pub data_section_offset: u64,
    /// Ordered map of Zarr v3 array keys to [`OrbaxOcdbtArrayEntry`] descriptors.
    pub arrays: BTreeMap<String, OrbaxOcdbtArrayEntry>,
}

/// Dependency-injected port for zero-copy `Orbax` (`OCDBT` B-tree + Zarr v3) manifest parsing and multi-chip BAR2 P2P shard slice planning (`Phase 2` §5.3,
///
/// `OrbaxOcdbtP2pLoaderPort`).
pub trait OrbaxOcdbtP2pLoaderPort {
    /// Parses the 8-byte [`ORBAX_OCDBT_MAGIC`], 8-byte little-endian JSON manifest length,
    ///
    /// and Zarr v3 B-tree leaf chunk metadata from `manifest_path` without reading tensor chunk bytes into host memory.
    ///
    /// # Arguments
    ///
    /// * `manifest_path` - Path to the `Orbax` `.ocdbt` shard file.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::OrbaxOcdbtCheckpointFormatError`] on corrupt magic bytes, truncated header,
    /// malformed JSON, unsupported `data_type`, invalid chunk grid, overlapping/non-contiguous chunks,
    /// or truncated chunk payloads.
    fn parse_orbax_ocdbt_manifest(
        &self,
        manifest_path: &std::path::Path,
    ) -> LibTpuResult<OrbaxOcdbtCheckpointManifest>;

    /// Computes per-chip [`SafetensorsShardSlicePlan`] descriptors for `array_key` across `target_devices` under `placement` (`ReplicatedAllChips`, `RowShardedAxis0`,
    ///
    /// `ColumnShardedAxis1`).
    ///
    /// # Arguments
    ///
    /// * `manifest_path` - Path to the `Orbax` `.ocdbt` shard file (for diagnostics).
    /// * `manifest` - Parsed [`OrbaxOcdbtCheckpointManifest`].
    /// * `array_key` - Target Zarr v3 array key inside `manifest`.
    /// * `target_devices` - Non-empty ordered slice of target [`DeviceId`]s.
    /// * `placement` - [`CheckpointShardPlacementSpec`] sharding policy.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::OrbaxOcdbtCheckpointFormatError`] if `array_key` is absent,
    /// `target_devices` is empty, or the sharded axis is out of rank or not divisible by `target_devices.len()`.
    fn plan_sharded_orbax_slices(
        &self,
        manifest_path: &std::path::Path,
        manifest: &OrbaxOcdbtCheckpointManifest,
        array_key: &str,
        target_devices: &[DeviceId],
        placement: CheckpointShardPlacementSpec,
    ) -> LibTpuResult<Vec<SafetensorsShardSlicePlan>>;
}

/// Stateless zero-copy `Orbax` (`OCDBT` + Zarr v3) header parser and shard planner (`OrbaxOcdbtHeaderParser`).
#[derive(Debug, Clone, Copy, Default)]
pub struct OrbaxOcdbtHeaderParser;

impl OrbaxOcdbtHeaderParser {
    /// Decodes a Zarr v3 `"data_type"` string into `(ElementType, bits_per_element)`.
    ///
    /// # Arguments
    ///
    /// * `manifest_path` - Checkpoint path for error diagnostics.
    /// * `array_key` - Zarr v3 array key.
    /// * `raw_dtype` - Raw Zarr v3 `"data_type"` string.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::OrbaxOcdbtCheckpointFormatError`] if `raw_dtype` is unknown.
    pub fn decode_zarr_v3_dtype(
        manifest_path: &str,
        array_key: &str,
        raw_dtype: &str,
    ) -> LibTpuResult<(ElementType, u64)> {
        match raw_dtype {
            "bool" | "BOOL" => Ok((ElementType::Pred, 8)),
            "int8" | "I8" => Ok((ElementType::S8, 8)),
            "uint8" | "U8" => Ok((ElementType::U8, 8)),
            "float8_e5m2" | "F8_E5M2" => Ok((ElementType::F8E5M2, 8)),
            "float8_e4m3fn" | "F8_E4M3" => Ok((ElementType::F8E4M3Fn, 8)),
            "float4_e2m1fn" | "F4_E2M1" => Ok((ElementType::F4E2M1Fn, 4)),
            "int16" | "I16" => Ok((ElementType::S16, 16)),
            "uint16" | "U16" => Ok((ElementType::U16, 16)),
            "float16" | "F16" => Ok((ElementType::F16, 16)),
            "bfloat16" | "BF16" => Ok((ElementType::Bf16, 16)),
            "int32" | "I32" => Ok((ElementType::S32, 32)),
            "uint32" | "U32" => Ok((ElementType::U32, 32)),
            "float32" | "F32" => Ok((ElementType::F32, 32)),
            "int64" | "I64" => Ok((ElementType::S64, 64)),
            "uint64" | "U64" => Ok((ElementType::U64, 64)),
            "float64" | "F64" => Ok((ElementType::F64, 64)),
            _ => Err(LibTpuError::orbax_ocdbt_checkpoint_format_error(
                String::from(manifest_path),
                String::from(array_key),
                0,
                0,
                0,
                format!("Unsupported Orbax Zarr v3 data_type '{raw_dtype}'"),
            )),
        }
    }

    /// Maps an I/O result during `Orbax` OCDBT header inspection into [`LibTpuError::OrbaxOcdbtCheckpointFormatError`].
    ///
    /// # Arguments
    ///
    /// * `io_res` - Raw `std::io::Result<T>`.
    /// * `path_str` - Stringified manifest path.
    /// * `section` - Logical header section tag.
    /// * `expected_bytes` - Expected byte count.
    /// * `actual_bytes` - Observed byte count.
    /// * `context` - Human-readable context message.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::OrbaxOcdbtCheckpointFormatError`] when `io_res` is `Err`.
    pub(super) fn map_ocdbt_io<T>(
        io_res: std::io::Result<T>,
        path_str: &str,
        section: &str,
        expected_bytes: u64,
        actual_bytes: u64,
        context: &str,
    ) -> LibTpuResult<T> {
        match io_res {
            Ok(v) => Ok(v),
            Err(err) => Err(LibTpuError::orbax_ocdbt_checkpoint_format_error(
                String::from(path_str),
                String::from(section),
                0,
                expected_bytes,
                actual_bytes,
                format!("{context}: {err}"),
            )),
        }
    }
}

impl OrbaxOcdbtP2pLoaderPort for OrbaxOcdbtHeaderParser {
    #[allow(clippy::too_many_lines)]
    fn parse_orbax_ocdbt_manifest(
        &self,
        manifest_path: &std::path::Path,
    ) -> LibTpuResult<OrbaxOcdbtCheckpointManifest> {
        use std::io::Read as _;
        let path_str = manifest_path.to_string_lossy().into_owned();
        let mut file = Self::map_ocdbt_io(
            std::fs::File::open(manifest_path),
            &path_str,
            "<file>",
            16,
            0,
            "Failed to open Orbax OCDBT manifest",
        )?;
        let total_file_bytes = Self::map_ocdbt_io(
            file.metadata(),
            &path_str,
            "<metadata>",
            16,
            0,
            "Failed to stat Orbax OCDBT manifest",
        )?
        .len();
        let mut prefix = [0_u8; 16];
        Self::map_ocdbt_io(
            file.read_exact(&mut prefix),
            &path_str,
            "<prefix>",
            16,
            total_file_bytes,
            "Truncated 16-byte Orbax OCDBT magic+length prefix",
        )?;
        let magic_slice = prefix.get(..8).unwrap_or(&[]);
        if magic_slice != ORBAX_OCDBT_MAGIC {
            return Err(LibTpuError::orbax_ocdbt_checkpoint_format_error(
                path_str,
                String::from("<magic>"),
                0,
                16,
                total_file_bytes,
                String::from("Invalid Orbax OCDBT magic header (expected b\"OCDBT\\0\\x01\\0\")"),
            ));
        }
        let mut len_arr = [0_u8; 8];
        len_arr.copy_from_slice(prefix.get(8..16).unwrap_or(&[0_u8; 8]));
        let json_len = u64::from_le_bytes(len_arr);
        if json_len == 0 || json_len > MAX_ORBAX_OCDBT_MANIFEST_BYTES {
            return Err(LibTpuError::orbax_ocdbt_checkpoint_format_error(
                path_str,
                String::from("<json_len>"),
                0,
                MAX_ORBAX_OCDBT_MANIFEST_BYTES,
                json_len,
                format!("Invalid Orbax OCDBT JSON length {json_len}"),
            ));
        }
        let data_section_offset = 16_u64.saturating_add(json_len);
        if total_file_bytes < data_section_offset {
            return Err(LibTpuError::orbax_ocdbt_checkpoint_format_error(
                path_str,
                String::from("<header>"),
                0,
                data_section_offset,
                total_file_bytes,
                format!(
                    "Truncated Orbax OCDBT JSON manifest: file has {total_file_bytes}B < {data_section_offset}B"
                ),
            ));
        }
        let payload_bytes = total_file_bytes - data_section_offset;
        let json_usize = usize::try_from(json_len).unwrap_or(0);
        let mut json_bytes = vec![0_u8; json_usize];
        Self::map_ocdbt_io(
            file.read_exact(&mut json_bytes),
            &path_str,
            "<json>",
            json_len,
            total_file_bytes,
            "Failed reading Orbax OCDBT JSON manifest",
        )?;
        let root_val: serde_json::Value = serde_json::from_slice(&json_bytes).map_err(|err| {
            LibTpuError::orbax_ocdbt_checkpoint_format_error(
                path_str.clone(),
                String::from("<json>"),
                0,
                json_len,
                json_len,
                format!("Malformed Orbax OCDBT JSON manifest: {err}"),
            )
        })?;
        let Some(root_obj) = root_val.as_object() else {
            return Err(LibTpuError::orbax_ocdbt_checkpoint_format_error(
                path_str,
                String::from("<json>"),
                0,
                json_len,
                json_len,
                String::from("Orbax OCDBT JSON root must be an object"),
            ));
        };
        if root_obj.get("format").and_then(serde_json::Value::as_str) != Some("orbax_ocdbt_zarr_v3")
        {
            return Err(LibTpuError::orbax_ocdbt_checkpoint_format_error(
                path_str,
                String::from("<format>"),
                0,
                json_len,
                json_len,
                String::from("Orbax OCDBT manifest format must equal 'orbax_ocdbt_zarr_v3'"),
            ));
        }
        let btree_root_offset = OcdbtBtreeRootOffset(
            root_obj
                .get("btree_root_offset")
                .and_then(serde_json::Value::as_u64)
                .unwrap_or(16),
        );
        let Some(arrays_obj) = root_obj
            .get("arrays")
            .and_then(serde_json::Value::as_object)
        else {
            return Err(LibTpuError::orbax_ocdbt_checkpoint_format_error(
                path_str,
                String::from("<arrays>"),
                0,
                json_len,
                json_len,
                String::from("Orbax OCDBT manifest missing 'arrays' object"),
            ));
        };

        let mut arrays = BTreeMap::new();
        let mut all_non_empty_spans: Vec<(u64, u64, String)> = Vec::new();
        for (key, arr_val) in arrays_obj {
            let Some(arr_obj) = arr_val.as_object() else {
                return Err(LibTpuError::orbax_ocdbt_checkpoint_format_error(
                    path_str,
                    key.clone(),
                    0,
                    0,
                    0,
                    format!("Array entry '{key}' must be a JSON object"),
                ));
            };
            let Some(dt_str) = arr_obj.get("data_type").and_then(serde_json::Value::as_str) else {
                return Err(LibTpuError::orbax_ocdbt_checkpoint_format_error(
                    path_str,
                    key.clone(),
                    0,
                    0,
                    0,
                    format!("Array entry '{key}' missing string 'data_type'"),
                ));
            };
            let (element_type, elem_bits) = Self::decode_zarr_v3_dtype(&path_str, key, dt_str)?;
            let Some(shape_arr) = arr_obj.get("shape").and_then(serde_json::Value::as_array) else {
                return Err(LibTpuError::orbax_ocdbt_checkpoint_format_error(
                    path_str,
                    key.clone(),
                    0,
                    0,
                    0,
                    format!("Array entry '{key}' missing 'shape' array"),
                ));
            };
            let mut dims = Vec::with_capacity(shape_arr.len());
            let mut num_elems = 1_u64;
            for dv in shape_arr {
                let Some(du) = dv.as_u64() else {
                    return Err(LibTpuError::orbax_ocdbt_checkpoint_format_error(
                        path_str,
                        key.clone(),
                        0,
                        0,
                        0,
                        format!("Array '{key}' has negative or non-integer dimension"),
                    ));
                };
                let Ok(di) = i64::try_from(du) else {
                    return Err(LibTpuError::orbax_ocdbt_checkpoint_format_error(
                        path_str,
                        key.clone(),
                        0,
                        0,
                        0,
                        format!("Array '{key}' dimension {du} overflows i64"),
                    ));
                };
                let Some(prod) = num_elems.checked_mul(du) else {
                    return Err(LibTpuError::orbax_ocdbt_checkpoint_format_error(
                        path_str,
                        key.clone(),
                        0,
                        u64::MAX,
                        payload_bytes,
                        format!("Array '{key}' element count overflows u64"),
                    ));
                };
                num_elems = prod;
                dims.push(di);
            }
            let Some(total_bits) = num_elems.checked_mul(elem_bits) else {
                return Err(LibTpuError::orbax_ocdbt_checkpoint_format_error(
                    path_str,
                    key.clone(),
                    0,
                    u64::MAX,
                    payload_bytes,
                    format!("Array '{key}' bit length overflows u64"),
                ));
            };
            let expected_bytes = total_bits.div_ceil(8);

            let (grid_r, grid_c) = if let Some(grid_arr) = arr_obj
                .get("chunk_grid")
                .and_then(serde_json::Value::as_array)
                && grid_arr.len() == 2
            {
                let r = grid_arr
                    .first()
                    .and_then(serde_json::Value::as_u64)
                    .and_then(|v| usize::try_from(v).ok())
                    .unwrap_or(0);
                let c = grid_arr
                    .get(1)
                    .and_then(serde_json::Value::as_u64)
                    .and_then(|v| usize::try_from(v).ok())
                    .unwrap_or(0);
                (r, c)
            } else {
                (1_usize, 1_usize)
            };
            let chunk_grid = ZarrV3ChunkGridShape::new_checked(&path_str, key, grid_r, grid_c)?;

            let Some(chunks_arr) = arr_obj
                .get("chunks")
                .and_then(serde_json::Value::as_array)
                .filter(|a| !a.is_empty())
            else {
                return Err(LibTpuError::orbax_ocdbt_checkpoint_format_error(
                    path_str,
                    key.clone(),
                    0,
                    expected_bytes,
                    0,
                    format!("Array '{key}' requires a non-empty 'chunks' array"),
                ));
            };
            let mut chunks: Vec<OcdbtChunkByteSpan> = Vec::with_capacity(chunks_arr.len());
            let mut accum_len = 0_u64;
            for (c_idx, cv) in chunks_arr.iter().enumerate() {
                let c_u32 = u32::try_from(c_idx).unwrap_or(u32::MAX);
                let (Some(off), Some(len)) = (
                    cv.get("offset").and_then(serde_json::Value::as_u64),
                    cv.get("length").and_then(serde_json::Value::as_u64),
                ) else {
                    return Err(LibTpuError::orbax_ocdbt_checkpoint_format_error(
                        path_str,
                        key.clone(),
                        c_u32,
                        expected_bytes,
                        0,
                        format!("Chunk {c_idx} of '{key}' missing u64 'offset'/'length'"),
                    ));
                };
                let span = if len == 0 && expected_bytes == 0 && off <= payload_bytes {
                    OcdbtChunkByteSpan {
                        offset: off,
                        length: 0,
                    }
                } else {
                    OcdbtChunkByteSpan::new_checked(&path_str, key, c_u32, off, len, payload_bytes)?
                };
                if let Some(prev) = chunks.last().copied()
                    && prev.end_offset() != span.offset
                {
                    return Err(LibTpuError::orbax_ocdbt_checkpoint_format_error(
                        path_str,
                        key.clone(),
                        c_u32,
                        prev.end_offset(),
                        span.offset,
                        format!(
                            "Non-contiguous Zarr v3 chunk {c_idx} in '{key}': expected offset {}, got {}",
                            prev.end_offset(),
                            span.offset
                        ),
                    ));
                }
                accum_len = accum_len.saturating_add(span.length);
                chunks.push(span);
            }
            if accum_len != expected_bytes {
                return Err(LibTpuError::orbax_ocdbt_checkpoint_format_error(
                    path_str,
                    key.clone(),
                    0,
                    expected_bytes,
                    accum_len,
                    format!("Array '{key}' chunk sum {accum_len}B != expected {expected_bytes}B"),
                ));
            }
            let base_off = chunks.first().map_or(0, |c| c.offset);
            let contiguous_span = OcdbtChunkByteSpan {
                offset: base_off,
                length: accum_len,
            };
            if accum_len > 0 {
                all_non_empty_spans.push((
                    contiguous_span.offset,
                    contiguous_span.end_offset(),
                    key.clone(),
                ));
            }
            arrays.insert(
                key.clone(),
                OrbaxOcdbtArrayEntry {
                    array_key: key.clone(),
                    element_type,
                    dims,
                    chunk_grid,
                    chunks,
                    contiguous_span,
                },
            );
        }

        all_non_empty_spans.sort_by_key(|(s, e, _)| (*s, *e));
        for ((_, prev_end, prev_key), (curr_start, _, curr_key)) in all_non_empty_spans
            .iter()
            .zip(all_non_empty_spans.iter().skip(1))
        {
            if prev_end > curr_start {
                return Err(LibTpuError::orbax_ocdbt_checkpoint_format_error(
                    path_str,
                    curr_key.clone(),
                    0,
                    *curr_start,
                    *prev_end,
                    format!(
                        "Overlapping Orbax OCDBT chunks between '{prev_key}' (end={prev_end}) and '{curr_key}' (start={curr_start})"
                    ),
                ));
            }
        }

        Ok(OrbaxOcdbtCheckpointManifest {
            btree_root_offset,
            data_section_offset,
            arrays,
        })
    }

    #[allow(clippy::too_many_lines)]
    fn plan_sharded_orbax_slices(
        &self,
        manifest_path: &std::path::Path,
        manifest: &OrbaxOcdbtCheckpointManifest,
        array_key: &str,
        target_devices: &[DeviceId],
        placement: CheckpointShardPlacementSpec,
    ) -> LibTpuResult<Vec<SafetensorsShardSlicePlan>> {
        let path_str = manifest_path.to_string_lossy().into_owned();
        if target_devices.is_empty() {
            return Err(LibTpuError::orbax_ocdbt_checkpoint_format_error(
                path_str,
                String::from(array_key),
                0,
                1,
                0,
                String::from("target_devices must contain at least one TPU device"),
            ));
        }
        let Some(entry) = manifest.arrays.get(array_key) else {
            return Err(LibTpuError::orbax_ocdbt_checkpoint_format_error(
                path_str,
                String::from(array_key),
                0,
                0,
                0,
                format!("Zarr v3 array '{array_key}' not found in Orbax OCDBT manifest"),
            ));
        };
        let num_shards = target_devices.len();
        let num_shards_i64 = i64::try_from(num_shards).unwrap_or(1);
        let base_file_off = manifest
            .data_section_offset
            .saturating_add(entry.contiguous_span.offset);
        let total_bytes = usize::try_from(entry.contiguous_span.length).unwrap_or(0);

        match placement {
            CheckpointShardPlacementSpec::ReplicatedAllChips => {
                let full_shape = Shape::new(entry.element_type, entry.dims.clone(), None, None)?;
                let mut plans = Vec::with_capacity(num_shards);
                for (shard_index, &device_id) in target_devices.iter().enumerate() {
                    plans.push(SafetensorsShardSlicePlan {
                        shard_index,
                        device_id,
                        shard_shape: full_shape.clone(),
                        contiguous_file_slice: Some((base_file_off, total_bytes)),
                        column_strided_plan: None,
                    });
                }
                Ok(plans)
            }
            CheckpointShardPlacementSpec::RowShardedAxis0 => {
                let Some(&d0) = entry.dims.first() else {
                    return Err(LibTpuError::orbax_ocdbt_checkpoint_format_error(
                        path_str,
                        String::from(array_key),
                        0,
                        num_shards as u64,
                        0,
                        format!("Scalar array '{array_key}' cannot be row-sharded along axis 0"),
                    ));
                };
                if d0 < num_shards_i64 || (d0 % num_shards_i64) != 0 {
                    return Err(LibTpuError::orbax_ocdbt_checkpoint_format_error(
                        path_str,
                        String::from(array_key),
                        0,
                        num_shards as u64,
                        u64::try_from(d0).unwrap_or(0),
                        format!(
                            "Axis-0 extent {d0} of '{array_key}' is not evenly divisible by {num_shards} shards"
                        ),
                    ));
                }
                let mut shard_dims = Vec::with_capacity(entry.dims.len());
                shard_dims.push(d0 / num_shards_i64);
                shard_dims.extend_from_slice(entry.dims.get(1..).unwrap_or_default());
                let shard_shape = Shape::new(entry.element_type, shard_dims, None, None)?;
                let shard_bytes = shard_shape.unpadded_byte_size().0;
                let mut plans = Vec::with_capacity(num_shards);
                for (shard_index, &device_id) in target_devices.iter().enumerate() {
                    let shard_off =
                        base_file_off.saturating_add((shard_index * shard_bytes) as u64);
                    plans.push(SafetensorsShardSlicePlan {
                        shard_index,
                        device_id,
                        shard_shape: shard_shape.clone(),
                        contiguous_file_slice: Some((shard_off, shard_bytes)),
                        column_strided_plan: None,
                    });
                }
                Ok(plans)
            }
            CheckpointShardPlacementSpec::ColumnShardedAxis1 => {
                let (Some(&d0), Some(&d1)) = (entry.dims.first(), entry.dims.get(1)) else {
                    return Err(LibTpuError::orbax_ocdbt_checkpoint_format_error(
                        path_str,
                        String::from(array_key),
                        0,
                        2,
                        entry.dims.len() as u64,
                        format!(
                            "Array '{array_key}' of rank {} requires rank >= 2 for ColumnShardedAxis1",
                            entry.dims.len()
                        ),
                    ));
                };
                if d1 < num_shards_i64 || (d1 % num_shards_i64) != 0 {
                    return Err(LibTpuError::orbax_ocdbt_checkpoint_format_error(
                        path_str,
                        String::from(array_key),
                        0,
                        num_shards as u64,
                        u64::try_from(d1).unwrap_or(0),
                        format!(
                            "Axis-1 extent {d1} of '{array_key}' is not evenly divisible by {num_shards} shards"
                        ),
                    ));
                }
                let mut shard_dims = Vec::with_capacity(entry.dims.len());
                shard_dims.push(d0);
                shard_dims.push(d1 / num_shards_i64);
                shard_dims.extend_from_slice(entry.dims.get(2..).unwrap_or_default());
                let shard_shape = Shape::new(entry.element_type, shard_dims, None, None)?;
                let num_rows = usize::try_from(d0).unwrap_or(0);
                let full_row_bytes = total_bytes.checked_div(num_rows).unwrap_or(0);
                let shard_row_bytes = shard_shape
                    .unpadded_byte_size()
                    .0
                    .checked_div(num_rows)
                    .unwrap_or(0);
                let mut plans = Vec::with_capacity(num_shards);
                for (shard_index, &device_id) in target_devices.iter().enumerate() {
                    let col_byte_off = shard_index * shard_row_bytes;
                    plans.push(SafetensorsShardSlicePlan {
                        shard_index,
                        device_id,
                        shard_shape: shard_shape.clone(),
                        contiguous_file_slice: None,
                        column_strided_plan: Some((
                            base_file_off,
                            num_rows,
                            full_row_bytes,
                            col_byte_off,
                        )),
                    });
                }
                Ok(plans)
            }
        }
    }
}

/// Serializes an ordered slice of `(array_key, zarr_v3_dtype, shape, raw_bytes)` tuples into a canonical 16-byte-prefixed (`ORBAX_OCDBT_MAGIC` + `u64` LE length) `Orbax`
///
/// OCDBT + Zarr v3 binary shard.
///
/// # Arguments
///
/// * `arrays` - Slice of `(array_key, zarr_dtype_str, dims, little_endian_payload)` descriptors.
#[must_use]
pub fn encode_orbax_ocdbt_checkpoint_bytes(arrays: &[(&str, &str, &[i64], &[u8])]) -> Vec<u8> {
    let mut arrays_map = serde_json::Map::new();
    let mut running_offset = 0_u64;
    for &(key, dtype_str, dims, bytes) in arrays {
        let start = running_offset;
        let len = bytes.len() as u64;
        running_offset = start.saturating_add(len);
        let grid_r = dims
            .first()
            .copied()
            .and_then(|d| u64::try_from(d).ok())
            .unwrap_or(1)
            .max(1);
        let grid_c = dims
            .get(1)
            .copied()
            .and_then(|d| u64::try_from(d).ok())
            .unwrap_or(1)
            .max(1);
        let mut chunk_obj = serde_json::Map::new();
        chunk_obj.insert(
            String::from("offset"),
            serde_json::Value::Number(serde_json::Number::from(start)),
        );
        chunk_obj.insert(
            String::from("length"),
            serde_json::Value::Number(serde_json::Number::from(len)),
        );
        let mut entry = serde_json::Map::new();
        entry.insert(
            String::from("data_type"),
            serde_json::Value::String(String::from(dtype_str)),
        );
        entry.insert(
            String::from("shape"),
            serde_json::Value::Array(
                dims.iter()
                    .map(|&d| serde_json::Value::Number(serde_json::Number::from(d)))
                    .collect(),
            ),
        );
        entry.insert(
            String::from("chunk_grid"),
            serde_json::Value::Array(vec![
                serde_json::Value::Number(serde_json::Number::from(grid_r)),
                serde_json::Value::Number(serde_json::Number::from(grid_c)),
            ]),
        );
        entry.insert(
            String::from("chunks"),
            serde_json::Value::Array(vec![serde_json::Value::Object(chunk_obj)]),
        );
        arrays_map.insert(String::from(key), serde_json::Value::Object(entry));
    }
    let mut root = serde_json::Map::new();
    root.insert(
        String::from("format"),
        serde_json::Value::String(String::from("orbax_ocdbt_zarr_v3")),
    );
    root.insert(
        String::from("btree_root_offset"),
        serde_json::Value::Number(serde_json::Number::from(16_u64)),
    );
    root.insert(
        String::from("arrays"),
        serde_json::Value::Object(arrays_map),
    );
    let mut json_bytes = serde_json::to_vec(&serde_json::Value::Object(root)).unwrap_or_default();
    while (json_bytes.len() % 8) != 0 {
        json_bytes.push(b' ');
    }
    let mut out =
        Vec::with_capacity(16 + json_bytes.len() + usize::try_from(running_offset).unwrap_or(0));
    out.extend_from_slice(&ORBAX_OCDBT_MAGIC);
    out.extend_from_slice(&(json_bytes.len() as u64).to_le_bytes());
    out.extend_from_slice(&json_bytes);
    for &(_, _, _, bytes) in arrays {
        out.extend_from_slice(bytes);
    }
    out
}
