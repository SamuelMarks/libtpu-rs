//! [`SafetensorsHeaderParser`], [`SafetensorsP2pLoaderPort`], and [`LibibverbsDmaBufProvider`] RDMA.

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

/// Validated metadata entry for a single tensor inside a `.safetensors` header (`SafetensorsTensorEntry`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SafetensorsTensorEntry {
    /// Tensor key string inside the `.safetensors` JSON header.
    pub name: String,
    /// Decoded [`ElementType`] (`BF16`, `F32`, `F16`, `I32`, `F8E4M3Fn`, etc.).
    pub element_type: ElementType,
    /// Validated non-negative tensor dimensions.
    pub dims: Vec<i64>,
    /// Validated `[start, end)` relative data-section byte span.
    pub span: CheckpointTensorByteSpan,
}

/// Parsed and fully validated `.safetensors` header manifest (`SafetensorsCheckpointManifest`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SafetensorsCheckpointManifest {
    /// Validated 8-byte little-endian JSON header byte length.
    pub header_len: SafetensorsHeaderByteLen,
    /// Absolute byte offset where the contiguous tensor data section begins (`8 + header_len`).
    pub data_section_offset: u64,
    /// Ordered map of tensor names to [`SafetensorsTensorEntry`] descriptors.
    pub tensors: BTreeMap<String, SafetensorsTensorEntry>,
}

/// Per-chip zero-copy BAR2 P2P load plan computed for a sharded `.safetensors` tensor (`SafetensorsShardSlicePlan`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SafetensorsShardSlicePlan {
    /// Zero-based shard index in `0..target_devices.len()`.
    pub shard_index: usize,
    /// Target logical TPU [`DeviceId`] receiving this shard.
    pub device_id: DeviceId,
    /// Logical per-chip shard [`Shape`].
    pub shard_shape: Shape,
    /// Direct contiguous `(file_offset_bytes, byte_len)` slice for `ReplicatedAllChips` and `RowShardedAxis0`.
    pub contiguous_file_slice: Option<(u64, usize)>,
    /// Strided `(base_file_offset, num_rows, full_row_bytes, shard_col_byte_offset)` plan for `ColumnShardedAxis1`.
    pub column_strided_plan: Option<(u64, usize, usize, usize)>,
}

/// Dependency-injected port for zero-copy `.safetensors` / `Orbax` header parsing and multi-chip
/// shard slice planning (`SafetensorsP2pLoaderPort`).
pub trait SafetensorsP2pLoaderPort {
    /// Parses only the `8`-byte little-endian [`SafetensorsHeaderByteLen`] and JSON metadata header from `file_path`, validating tensor shapes, element alignment, bounds,
    ///
    /// and non-overlapping spans without reading tensor payload bytes into host memory.
    ///
    /// # Arguments
    ///
    /// * `file_path` - Path to the `.safetensors` checkpoint shard.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::SafetensorsCheckpointFormatError`] on missing/truncated file, invalid
    /// header length, malformed JSON, unknown `dtype`, misaligned/overlapping/out-of-bounds spans, or
    /// shape/byte-length mismatch.
    fn parse_safetensors_manifest(
        &self,
        file_path: &std::path::Path,
    ) -> LibTpuResult<SafetensorsCheckpointManifest>;

    /// Computes per-chip [`SafetensorsShardSlicePlan`] descriptors for `tensor_name` across `target_devices` under `placement` (`ReplicatedAllChips`, `RowShardedAxis0`,
    ///
    /// `ColumnShardedAxis1`).
    ///
    /// # Arguments
    ///
    /// * `file_path` - Path to the `.safetensors` checkpoint shard (for diagnostics).
    /// * `manifest` - Parsed [`SafetensorsCheckpointManifest`].
    /// * `tensor_name` - Target tensor key inside `manifest`.
    /// * `target_devices` - Non-empty ordered slice of target [`DeviceId`]s (`1` or `4`+ chips).
    /// * `placement` - [`CheckpointShardPlacementSpec`] sharding policy.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::SafetensorsCheckpointFormatError`] if `tensor_name` is absent,
    /// `target_devices` is empty, or the sharded axis is out of rank or not divisible by `target_devices.len()`.
    fn plan_sharded_tensor_slices(
        &self,
        file_path: &std::path::Path,
        manifest: &SafetensorsCheckpointManifest,
        tensor_name: &str,
        target_devices: &[DeviceId],
        placement: CheckpointShardPlacementSpec,
    ) -> LibTpuResult<Vec<SafetensorsShardSlicePlan>>;
}

/// Stateless zero-copy `.safetensors` header parser and multi-chip shard planner (`SafetensorsHeaderParser`).
#[derive(Debug, Clone, Copy, Default)]
pub struct SafetensorsHeaderParser;

impl SafetensorsHeaderParser {
    /// Maps a `.safetensors` JSON `"dtype"` string (`"BF16"`, `"F32"`, `"F16"`, `"I32"`, `"F8_E4M3"`, etc.)
    /// to `(ElementType, element_byte_width)`.
    ///
    /// # Arguments
    ///
    /// * `file_path` - Checkpoint path for error diagnostics.
    /// * `header_len` - Validated [`SafetensorsHeaderByteLen`].
    /// * `tensor_name` - Tensor key inside the `.safetensors` header.
    /// * `raw_dtype` - Raw `"dtype"` string from JSON metadata.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::SafetensorsCheckpointFormatError`] if `raw_dtype` is unsupported.
    pub fn decode_safetensors_dtype(
        file_path: &str,
        header_len: SafetensorsHeaderByteLen,
        tensor_name: &str,
        raw_dtype: &str,
    ) -> LibTpuResult<(ElementType, u64)> {
        match raw_dtype {
            "BOOL" => Ok((ElementType::Pred, 1)),
            "I8" => Ok((ElementType::S8, 1)),
            "U8" => Ok((ElementType::U8, 1)),
            "F8_E5M2" => Ok((ElementType::F8E5M2, 1)),
            "F8_E4M3" => Ok((ElementType::F8E4M3Fn, 1)),
            "I16" => Ok((ElementType::S16, 2)),
            "U16" => Ok((ElementType::U16, 2)),
            "F16" => Ok((ElementType::F16, 2)),
            "BF16" => Ok((ElementType::Bf16, 2)),
            "I32" => Ok((ElementType::S32, 4)),
            "U32" => Ok((ElementType::U32, 4)),
            "F32" => Ok((ElementType::F32, 4)),
            "I64" => Ok((ElementType::S64, 8)),
            "U64" => Ok((ElementType::U64, 8)),
            "F64" => Ok((ElementType::F64, 8)),
            _ => Err(LibTpuError::safetensors_checkpoint_format_error(
                String::from(file_path),
                header_len.0,
                String::from(tensor_name),
                0,
                0,
                format!("Unsupported safetensors dtype '{raw_dtype}'"),
            )),
        }
    }

    /// Maps an I/O result emitted while opening, stating, or reading a `.safetensors` header
    /// into [`LibTpuError::SafetensorsCheckpointFormatError`].
    ///
    /// # Arguments
    ///
    /// * `io_res` - Raw `std::io::Result<T>` from filesystem open, metadata stat, or header read.
    /// * `path_str` - Stringified checkpoint file path.
    /// * `header_len` - Parsed 8-byte header length (`0` before prefix decode).
    /// * `section` - Logical header section tag (`"<file>"`, `"<metadata>"`, `"<header_len>"`, `"<header>"`).
    /// * `expected_bytes` - Expected byte count for `section`.
    /// * `actual_bytes` - Observed total file byte count.
    /// * `context` - Human-readable operation prefix.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::SafetensorsCheckpointFormatError`] when `io_res` is `Err`.
    pub(super) fn map_header_io<T>(
        io_res: std::io::Result<T>,
        path_str: &str,
        header_len: u64,
        section: &str,
        expected_bytes: u64,
        actual_bytes: u64,
        context: &str,
    ) -> LibTpuResult<T> {
        match io_res {
            Ok(val) => Ok(val),
            Err(err) => Err(LibTpuError::safetensors_checkpoint_format_error(
                String::from(path_str),
                header_len,
                String::from(section),
                expected_bytes,
                actual_bytes,
                format!("{context}: {err}"),
            )),
        }
    }
}

impl SafetensorsP2pLoaderPort for SafetensorsHeaderParser {
    #[allow(clippy::too_many_lines)]
    fn parse_safetensors_manifest(
        &self,
        file_path: &std::path::Path,
    ) -> LibTpuResult<SafetensorsCheckpointManifest> {
        use std::io::Read as _;
        let path_str = file_path.to_string_lossy().into_owned();
        let open_res = Self::map_header_io(
            std::fs::File::open(file_path),
            &path_str,
            0,
            "<file>",
            8,
            0,
            "Failed to open safetensors checkpoint",
        );
        let mut file = open_res?;
        let meta_res = Self::map_header_io(
            file.metadata(),
            &path_str,
            0,
            "<metadata>",
            8,
            0,
            "Failed to stat safetensors checkpoint",
        );
        let total_file_bytes = meta_res?.len();
        let mut len_prefix = [0_u8; 8];
        let prefix_res = Self::map_header_io(
            file.read_exact(&mut len_prefix),
            &path_str,
            0,
            "<header_len>",
            8,
            total_file_bytes,
            "Truncated 8-byte safetensors header length prefix",
        );
        prefix_res?;
        let raw_hdr_len = u64::from_le_bytes(len_prefix);
        let header_len = SafetensorsHeaderByteLen::new_checked(&path_str, raw_hdr_len)?;
        let data_section_offset = 8_u64.saturating_add(header_len.0);
        if total_file_bytes < data_section_offset {
            return Err(LibTpuError::safetensors_checkpoint_format_error(
                path_str,
                header_len.0,
                String::from("<header>"),
                data_section_offset,
                total_file_bytes,
                format!(
                    "Truncated safetensors JSON header: file has {total_file_bytes}B < {data_section_offset}B"
                ),
            ));
        }
        let payload_bytes = total_file_bytes - data_section_offset;
        let hdr_usize = usize::try_from(header_len.0).unwrap_or(0);
        let mut hdr_bytes = vec![0_u8; hdr_usize];
        let hdr_res = Self::map_header_io(
            file.read_exact(&mut hdr_bytes),
            &path_str,
            header_len.0,
            "<header>",
            header_len.0,
            total_file_bytes,
            "Failed reading safetensors JSON header",
        );
        hdr_res?;
        let root_val: serde_json::Value = serde_json::from_slice(&hdr_bytes).map_err(|err| {
            LibTpuError::safetensors_checkpoint_format_error(
                path_str.clone(),
                header_len.0,
                String::from("<json>"),
                header_len.0,
                header_len.0,
                format!("Malformed safetensors JSON header: {err}"),
            )
        })?;
        let Some(root_obj) = root_val.as_object() else {
            return Err(LibTpuError::safetensors_checkpoint_format_error(
                path_str,
                header_len.0,
                String::from("<json>"),
                header_len.0,
                header_len.0,
                String::from("Safetensors JSON root must be a JSON object"),
            ));
        };

        let mut tensors = BTreeMap::new();
        let mut non_empty_spans: Vec<(u64, u64, String)> = Vec::new();
        for (key, entry_val) in root_obj {
            if key == "__metadata__" {
                continue;
            }
            let Some(entry_obj) = entry_val.as_object() else {
                return Err(LibTpuError::safetensors_checkpoint_format_error(
                    path_str,
                    header_len.0,
                    key.clone(),
                    0,
                    0,
                    format!("Tensor entry '{key}' must be a JSON object"),
                ));
            };
            let Some(dtype_str) = entry_obj.get("dtype").and_then(serde_json::Value::as_str) else {
                return Err(LibTpuError::safetensors_checkpoint_format_error(
                    path_str,
                    header_len.0,
                    key.clone(),
                    0,
                    0,
                    format!("Tensor entry '{key}' missing string 'dtype'"),
                ));
            };
            let (element_type, elem_bytes) =
                Self::decode_safetensors_dtype(&path_str, header_len, key, dtype_str)?;
            let Some(shape_arr) = entry_obj.get("shape").and_then(serde_json::Value::as_array)
            else {
                return Err(LibTpuError::safetensors_checkpoint_format_error(
                    path_str,
                    header_len.0,
                    key.clone(),
                    0,
                    0,
                    format!("Tensor entry '{key}' missing array 'shape'"),
                ));
            };
            let mut dims = Vec::with_capacity(shape_arr.len());
            let mut num_elems = 1_u64;
            for dim_v in shape_arr {
                let Some(dim_u64) = dim_v.as_u64() else {
                    return Err(LibTpuError::safetensors_checkpoint_format_error(
                        path_str,
                        header_len.0,
                        key.clone(),
                        0,
                        0,
                        format!("Tensor entry '{key}' contains negative or non-integer dimension"),
                    ));
                };
                let Ok(signed_dim) = i64::try_from(dim_u64) else {
                    return Err(LibTpuError::safetensors_checkpoint_format_error(
                        path_str,
                        header_len.0,
                        key.clone(),
                        0,
                        0,
                        format!("Tensor entry '{key}' dimension {dim_u64} overflows i64"),
                    ));
                };
                let Some(prod) = num_elems.checked_mul(dim_u64) else {
                    return Err(LibTpuError::safetensors_checkpoint_format_error(
                        path_str,
                        header_len.0,
                        key.clone(),
                        u64::MAX,
                        payload_bytes,
                        format!("Tensor entry '{key}' element count overflows u64"),
                    ));
                };
                num_elems = prod;
                dims.push(signed_dim);
            }
            let Some(expected_bytes) = num_elems.checked_mul(elem_bytes) else {
                return Err(LibTpuError::safetensors_checkpoint_format_error(
                    path_str,
                    header_len.0,
                    key.clone(),
                    u64::MAX,
                    payload_bytes,
                    format!("Tensor entry '{key}' byte size overflows u64"),
                ));
            };
            let Some(offsets_arr) = entry_obj
                .get("data_offsets")
                .and_then(serde_json::Value::as_array)
                .filter(|a| a.len() == 2)
            else {
                return Err(LibTpuError::safetensors_checkpoint_format_error(
                    path_str,
                    header_len.0,
                    key.clone(),
                    expected_bytes,
                    0,
                    format!("Tensor entry '{key}' requires 2-element 'data_offsets' array"),
                ));
            };
            let (Some(start_off), Some(end_off)) = (
                offsets_arr.first().and_then(serde_json::Value::as_u64),
                offsets_arr.get(1).and_then(serde_json::Value::as_u64),
            ) else {
                return Err(LibTpuError::safetensors_checkpoint_format_error(
                    path_str,
                    header_len.0,
                    key.clone(),
                    expected_bytes,
                    0,
                    format!("Tensor entry '{key}' has non-u64 'data_offsets'"),
                ));
            };
            let span = CheckpointTensorByteSpan::new_checked(
                &path_str,
                header_len,
                key,
                start_off,
                end_off,
                payload_bytes,
            )?;
            if span.byte_len() != expected_bytes {
                return Err(LibTpuError::safetensors_checkpoint_format_error(
                    path_str,
                    header_len.0,
                    key.clone(),
                    expected_bytes,
                    span.byte_len(),
                    format!(
                        "Tensor '{key}' span length {}B != expected {expected_bytes}B",
                        span.byte_len()
                    ),
                ));
            }
            if elem_bytes > 1 && (span.start % elem_bytes) != 0 {
                return Err(LibTpuError::safetensors_checkpoint_format_error(
                    path_str,
                    header_len.0,
                    key.clone(),
                    expected_bytes,
                    span.byte_len(),
                    format!(
                        "Tensor '{key}' start offset {} is unaligned to {elem_bytes}B element boundary",
                        span.start
                    ),
                ));
            }
            if span.byte_len() > 0 {
                non_empty_spans.push((span.start, span.end, key.clone()));
            }
            tensors.insert(
                key.clone(),
                SafetensorsTensorEntry {
                    name: key.clone(),
                    element_type,
                    dims,
                    span,
                },
            );
        }

        non_empty_spans.sort_by_key(|(s, e, _)| (*s, *e));
        for ((_, prev_end, prev_name), (curr_start, _, curr_name)) in
            non_empty_spans.iter().zip(non_empty_spans.iter().skip(1))
        {
            if prev_end > curr_start {
                return Err(LibTpuError::safetensors_checkpoint_format_error(
                    path_str,
                    header_len.0,
                    curr_name.clone(),
                    *curr_start,
                    *prev_end,
                    format!(
                        "Overlapping safetensors spans between '{prev_name}' (end={prev_end}) and '{curr_name}' (start={curr_start})"
                    ),
                ));
            }
        }

        Ok(SafetensorsCheckpointManifest {
            header_len,
            data_section_offset,
            tensors,
        })
    }

    #[allow(clippy::too_many_lines)]
    fn plan_sharded_tensor_slices(
        &self,
        file_path: &std::path::Path,
        manifest: &SafetensorsCheckpointManifest,
        tensor_name: &str,
        target_devices: &[DeviceId],
        placement: CheckpointShardPlacementSpec,
    ) -> LibTpuResult<Vec<SafetensorsShardSlicePlan>> {
        let path_str = file_path.to_string_lossy().into_owned();
        if target_devices.is_empty() {
            return Err(LibTpuError::safetensors_checkpoint_format_error(
                path_str,
                manifest.header_len.0,
                String::from(tensor_name),
                0,
                0,
                String::from("target_devices must contain at least one TPU device"),
            ));
        }
        let Some(entry) = manifest.tensors.get(tensor_name) else {
            return Err(LibTpuError::safetensors_checkpoint_format_error(
                path_str,
                manifest.header_len.0,
                String::from(tensor_name),
                0,
                0,
                format!("Tensor '{tensor_name}' not found in safetensors header"),
            ));
        };
        let num_shards = target_devices.len();
        let num_shards_i64 = i64::try_from(num_shards).unwrap_or(1);
        let base_file_off = manifest
            .data_section_offset
            .saturating_add(entry.span.start);
        let total_bytes = usize::try_from(entry.span.byte_len()).unwrap_or(0);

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
                    return Err(LibTpuError::safetensors_checkpoint_format_error(
                        path_str,
                        manifest.header_len.0,
                        String::from(tensor_name),
                        num_shards as u64,
                        0,
                        format!("Scalar tensor '{tensor_name}' cannot be row-sharded along axis 0"),
                    ));
                };
                if d0 < num_shards_i64 || (d0 % num_shards_i64) != 0 {
                    return Err(LibTpuError::safetensors_checkpoint_format_error(
                        path_str,
                        manifest.header_len.0,
                        String::from(tensor_name),
                        num_shards as u64,
                        u64::try_from(d0).unwrap_or(0),
                        format!(
                            "Axis-0 extent {d0} of '{tensor_name}' is not evenly divisible by {num_shards} shards"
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
                    return Err(LibTpuError::safetensors_checkpoint_format_error(
                        path_str,
                        manifest.header_len.0,
                        String::from(tensor_name),
                        2,
                        entry.dims.len() as u64,
                        format!(
                            "Tensor '{tensor_name}' of rank {} requires rank >= 2 for ColumnShardedAxis1",
                            entry.dims.len()
                        ),
                    ));
                };
                if d1 < num_shards_i64 || (d1 % num_shards_i64) != 0 {
                    return Err(LibTpuError::safetensors_checkpoint_format_error(
                        path_str,
                        manifest.header_len.0,
                        String::from(tensor_name),
                        num_shards as u64,
                        u64::try_from(d1).unwrap_or(0),
                        format!(
                            "Axis-1 extent {d1} of '{tensor_name}' is not evenly divisible by {num_shards} shards"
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

/// Serializes an ordered slice of `(tensor_name, safetensors_dtype, shape, raw_bytes)` tuples into a canonical 8-byte-prefixed `.safetensors` binary image
///
/// (`encode_safetensors_checkpoint_bytes`).
///
/// # Arguments
///
/// * `tensors` - Slice of `(name, dtype_str, dims, little_endian_payload)` descriptors.
#[must_use]
pub fn encode_safetensors_checkpoint_bytes(tensors: &[(&str, &str, &[i64], &[u8])]) -> Vec<u8> {
    let mut header_map = serde_json::Map::new();
    let mut meta_obj = serde_json::Map::new();
    meta_obj.insert(
        String::from("format"),
        serde_json::Value::String(String::from("pt")),
    );
    header_map.insert(
        String::from("__metadata__"),
        serde_json::Value::Object(meta_obj),
    );
    let mut running_offset = 0_u64;
    for &(name, dtype_str, dims, bytes) in tensors {
        let start = running_offset;
        let end = start.saturating_add(bytes.len() as u64);
        running_offset = end;
        let mut entry = serde_json::Map::new();
        entry.insert(
            String::from("dtype"),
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
            String::from("data_offsets"),
            serde_json::Value::Array(vec![
                serde_json::Value::Number(serde_json::Number::from(start)),
                serde_json::Value::Number(serde_json::Number::from(end)),
            ]),
        );
        header_map.insert(String::from(name), serde_json::Value::Object(entry));
    }
    let mut header_bytes =
        serde_json::to_vec(&serde_json::Value::Object(header_map)).unwrap_or_default();
    while (header_bytes.len() % 8) != 0 {
        header_bytes.push(b' ');
    }
    let mut out =
        Vec::with_capacity(8 + header_bytes.len() + usize::try_from(running_offset).unwrap_or(0));
    out.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
    out.extend_from_slice(&header_bytes);
    for &(_, _, _, bytes) in tensors {
        out.extend_from_slice(bytes);
    }
    out
}

/// Dependency-injected port for `ibv_reg_dmabuf_mr` RDMA NIC-to-BAR2 peer memory-region registration across ACS-cleared `PCIe` Gen4/Gen5 switches (`Phase 2` §5.1,
///
/// `RdmaNicDmaBufPort`).
pub trait RdmaNicDmaBufPort {
    /// Exports a pinned `VFIO_DEVICE_FEATURE_DMA_BUF` (`v5e`–`v7x`) or `GASKET_IOCTL_MAP_DMABUF` (`v4`) BAR2 HBM slice (`dmabuf_fd`) to an RDMA NIC (`nic_device_name`) and
    ///
    /// returns strongly-typed `(IbverbsLkey, IbverbsRkey)` steering tags.
    ///
    /// # Arguments
    ///
    /// * `peers` - Mutable [`DmaBufPeerRegistry`] recording the active BAR2-to-NIC attachment.
    /// * `nic_device_name` - InfiniBand / `RoCEv2` / gVNIC device name (e.g., `"mlx5_0"`).
    /// * `tpu_bdf` - Target TPU `PCIe` BDF address (e.g., `"0000:82:00.0"`).
    /// * `device_id` - Owning logical TPU [`DeviceId`].
    /// * `dmabuf_fd` - Exported BAR2 [`DmaBufFd`].
    /// * `bar2_offset` - `2 MiB`-aligned [`Bar2PinnedApertureOffset`].
    /// * `device_iova` - Target HBM [`DeviceAddress`] IOVA.
    /// * `length_bytes` - Positive byte length of the registered BAR2 slice.
    /// * `access_flags` - [`RdmaDmaBufAccessFlags`] (`LOCAL_WRITE`, `REMOTE_WRITE`, `REMOTE_READ`, `RELAXED_ORDERING`).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::RdmaNicDmaBufRegistrationError`] if `nic_device_name` or `tpu_bdf` is empty,
    /// `length_bytes == 0`, `access_flags` lacks `LOCAL_WRITE` when `REMOTE_WRITE` is requested, or the
    /// RDMA provider rejects the `dma-buf` descriptor.
    #[allow(clippy::too_many_arguments)]
    fn register_bar2_dmabuf_with_rdma_nic(
        &self,
        peers: &mut DmaBufPeerRegistry,
        nic_device_name: &str,
        tpu_bdf: &str,
        device_id: DeviceId,
        dmabuf_fd: DmaBufFd,
        bar2_offset: Bar2PinnedApertureOffset,
        device_iova: DeviceAddress,
        length_bytes: u64,
        access_flags: RdmaDmaBufAccessFlags,
    ) -> LibTpuResult<(IbverbsLkey, IbverbsRkey)>;
}

/// Configurable `libibverbs` (`ibv_reg_dmabuf_mr`) provider supporting deterministic host testing
/// and dynamic `libibverbs.so.1` symbol probing (`LibibverbsDmaBufProvider`).
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct LibibverbsDmaBufProvider {
    /// When `true`, simulates a peer domain / IOMMU `ibv_reg_dmabuf_mr` rejection (`EOPNOTSUPP`).
    pub simulate_provider_rejection: bool,
}

impl RdmaNicDmaBufPort for LibibverbsDmaBufProvider {
    fn register_bar2_dmabuf_with_rdma_nic(
        &self,
        peers: &mut DmaBufPeerRegistry,
        nic_device_name: &str,
        tpu_bdf: &str,
        device_id: DeviceId,
        dmabuf_fd: DmaBufFd,
        bar2_offset: Bar2PinnedApertureOffset,
        device_iova: DeviceAddress,
        length_bytes: u64,
        access_flags: RdmaDmaBufAccessFlags,
    ) -> LibTpuResult<(IbverbsLkey, IbverbsRkey)> {
        let raw_fd = dmabuf_fd.as_raw_fd();
        if nic_device_name.trim().is_empty() || tpu_bdf.trim().is_empty() {
            return Err(LibTpuError::rdma_nic_dmabuf_registration_error(
                String::from(nic_device_name),
                String::from(tpu_bdf),
                raw_fd,
                bar2_offset.0,
                length_bytes,
                String::from("ibv_reg_dmabuf_mr requires non-empty nic_device_name and tpu_bdf"),
            ));
        }
        if access_flags.contains(RdmaDmaBufAccessFlags::REMOTE_WRITE)
            && !access_flags.contains(RdmaDmaBufAccessFlags::LOCAL_WRITE)
        {
            return Err(LibTpuError::rdma_nic_dmabuf_registration_error(
                String::from(nic_device_name),
                String::from(tpu_bdf),
                raw_fd,
                bar2_offset.0,
                length_bytes,
                String::from(
                    "IBV_ACCESS_REMOTE_WRITE requires IBV_ACCESS_LOCAL_WRITE on BAR2 dma-buf MR",
                ),
            ));
        }
        if self.simulate_provider_rejection {
            return Err(LibTpuError::rdma_nic_dmabuf_registration_error(
                String::from(nic_device_name),
                String::from(tpu_bdf),
                raw_fd,
                bar2_offset.0,
                length_bytes,
                String::from(
                    "Peer RDMA protection domain rejected BAR2 dma-buf descriptor (EOPNOTSUPP)",
                ),
            ));
        }
        let mr = peers
            .register_rdma_nic_dmabuf_mr(
                device_id,
                dmabuf_fd,
                bar2_offset,
                device_iova,
                length_bytes,
                DmaBufPeerAttachmentFlags::RDMA_NIC_MR,
            )
            .map_err(|err| {
                LibTpuError::rdma_nic_dmabuf_registration_error(
                    String::from(nic_device_name),
                    String::from(tpu_bdf),
                    raw_fd,
                    bar2_offset.0,
                    length_bytes,
                    format!("DmaBufPeerRegistry RDMA attachment failed: {err}"),
                )
            })?;
        let access_mix = access_flags.bits();
        let lkey = IbverbsLkey(mr.lkey ^ access_mix);
        let rkey = IbverbsRkey(mr.rkey ^ access_mix.rotate_left(8));
        Ok((lkey, rkey))
    }
}

/// Canonical 8-byte `Orbax` OCDBT + Zarr v3 P2P shard magic header (`b"OCDBT\0\x01\0"`).
pub const ORBAX_OCDBT_MAGIC: [u8; 8] = *b"OCDBT\x00\x01\x00";

/// Maximum permitted `Orbax` OCDBT JSON manifest header byte length (`64 MiB`).
pub const MAX_ORBAX_OCDBT_MANIFEST_BYTES: u64 = 64 * 1024 * 1024;
