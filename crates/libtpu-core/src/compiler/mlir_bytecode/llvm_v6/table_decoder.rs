//! Section 0–8 table decoding, properties, and resource offset parsing for `V6Tables`.

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;
use std::fmt::Write as _;

impl V6Tables {
    /// Formats a Shardy `SdyTensorSharding` attribute at `sharding_idx` into a canonical GSPMD `OpSharding` string (`"{replicated}"`, `"{devices=[...]<=[...]}"`,
    ///
    /// or subgroup-replicated `"{devices=[...]<=[...]T(...) last_tile_dim_replicate}"`).
    ///
    /// # Arguments
    ///
    /// * `sharding_idx` - Attribute index of a [`RawV6Attr::SdyTensorSharding`] in `self.attrs`.
    #[allow(clippy::too_many_lines)]
    pub(super) fn fmt_sdy_tensor_sharding_as_op_sharding(&self, sharding_idx: usize) -> String {
        let Some(RawV6Attr::SdyTensorSharding(mesh_ref_idx, dim_idxs)) =
            self.attrs.get(sharding_idx)
        else {
            return String::from("{replicated}");
        };
        let mesh_name = match self.attrs.get(*mesh_ref_idx) {
            Some(RawV6Attr::SymRef(s) | RawV6Attr::Str(s)) => s.as_str(),
            _ => "",
        };
        let axis_idxs = self
            .props
            .iter()
            .find_map(|pv| {
                let m_i = usize::try_from(*pv.first()?).ok()?;
                let n_i = usize::try_from(*pv.get(1)?).ok()?;
                if let (Some(RawV6Attr::SdyMesh(axes)), Some(RawV6Attr::Str(nm))) =
                    (self.attrs.get(m_i), self.attrs.get(n_i))
                    && nm == mesh_name
                {
                    return Some(axes.as_slice());
                }
                None
            })
            .unwrap_or(&[]);
        let mesh_axes: Vec<(&str, i64)> = axis_idxs
            .iter()
            .filter_map(|&ma_idx| match self.attrs.get(ma_idx) {
                Some(RawV6Attr::SdyMeshAxis(m_ax, sz)) if *sz > 1 => Some((m_ax.as_str(), *sz)),
                _ => None,
            })
            .collect();
        let mut used_axes: Vec<usize> = Vec::with_capacity(mesh_axes.len());
        let mut factors = Vec::with_capacity(dim_idxs.len() + 1);
        for &d_idx in dim_idxs {
            let mut factor = 1_i64;
            if let Some(RawV6Attr::SdyDimSharding(ax_refs)) = self.attrs.get(d_idx) {
                for &ar_idx in ax_refs {
                    if let Some(RawV6Attr::SdyAxisRef(ax_name)) = self.attrs.get(ar_idx)
                        && let Some((mi, &(_, sz))) = mesh_axes
                            .iter()
                            .enumerate()
                            .find(|&(_, &(m_ax, _))| m_ax == ax_name)
                    {
                        factor = factor.saturating_mul(sz);
                        if !used_axes.contains(&mi) {
                            used_axes.push(mi);
                        }
                    }
                }
            }
            factors.push(factor);
        }
        if factors.iter().all(|&f| f <= 1) {
            return String::from("{replicated}");
        }
        let unused_axes: Vec<usize> = (0..mesh_axes.len())
            .filter(|mi| !used_axes.contains(mi))
            .collect();
        let rep_factor = unused_axes.iter().fold(1_i64, |acc, &mi| {
            acc.saturating_mul(mesh_axes.get(mi).map_or(1, |&(_, sz)| sz))
        });
        let rep_suffix = if rep_factor > 1 {
            factors.push(rep_factor);
            " last_tile_dim_replicate"
        } else {
            ""
        };
        let dims_s = factors
            .iter()
            .map(i64::to_string)
            .collect::<Vec<_>>()
            .join(",");
        let mut ordered_axes = used_axes;
        ordered_axes.extend_from_slice(&unused_axes);
        if ordered_axes.iter().enumerate().any(|(i, &ax)| i != ax) {
            let mesh_s = mesh_axes
                .iter()
                .map(|&(_, sz)| sz.to_string())
                .collect::<Vec<_>>()
                .join(",");
            let perm_s = ordered_axes
                .iter()
                .map(usize::to_string)
                .collect::<Vec<_>>()
                .join(",");
            format!("{{devices=[{dims_s}]<=[{mesh_s}]T({perm_s}){rep_suffix}}}")
        } else {
            let total: i64 = factors.iter().fold(1_i64, |a, &b| a.saturating_mul(b));
            format!("{{devices=[{dims_s}]<=[{total}]{rep_suffix}}}")
        }
    }

    /// Resolves a `SdyShardingPerValue` attribute at `attr_idx` into per-value `OpSharding` strings.
    ///
    /// # Arguments
    ///
    /// * `attr_idx` - Attribute index in `self.attrs`.
    pub(super) fn sdy_per_value_op_shardings(&self, attr_idx: usize) -> Vec<String> {
        match self.attrs.get(attr_idx) {
            Some(RawV6Attr::SdyShardingPerValue(sh_idxs)) => sh_idxs
                .iter()
                .map(|&si| self.fmt_sdy_tensor_sharding_as_op_sharding(si))
                .collect(),
            _ => Vec::new(),
        }
    }

    /// Formats a collective `replica_groups` attribute (`ReplicaGroupMeshAxesV1Attr` or 2D `DenseIntElementsV1Attr`) from `prop_vals` or `dict_attr_idx` into canonical
    ///
    /// `replica_groups = dense<[[...]]> : tensor<GxMxi64>` syntax.
    ///
    /// # Arguments
    ///
    /// * `prop_vals` - Decoded Section-8 property varint slice for the collective operation.
    /// * `dict_attr_idx` - Optional Section-2 dictionary attribute index on the operation.
    #[allow(clippy::too_many_lines)]
    pub(super) fn extract_collective_replica_groups_attr(
        &self,
        prop_vals: &[u64],
        dict_attr_idx: Option<usize>,
    ) -> Option<String> {
        let mut candidates = Vec::with_capacity(prop_vals.len() + 2);
        for &pv in prop_vals {
            candidates.push(usize::try_from(pv).unwrap_or(usize::MAX));
            if (pv & 1) != 0 {
                candidates.push(usize::try_from(pv >> 1).unwrap_or(usize::MAX));
            }
        }
        if let Some(di) = dict_attr_idx
            && let Some(vi) = self.dict_get(di, "replica_groups")
        {
            candidates.push(vi);
        }
        for attr_idx in candidates {
            match self.attrs.get(attr_idx) {
                Some(RawV6Attr::ReplicaGroupMeshAxes {
                    mesh_attr_idx,
                    axes_attr_idx,
                }) => {
                    let mesh_name = match self.attrs.get(*mesh_attr_idx) {
                        Some(RawV6Attr::SymRef(s) | RawV6Attr::Str(s)) => s.as_str(),
                        _ => "",
                    };
                    let axis_idxs = self
                        .props
                        .iter()
                        .find_map(|pv| {
                            let m_i = usize::try_from(*pv.first()?).ok()?;
                            let n_i = usize::try_from(*pv.get(1)?).ok()?;
                            if let (Some(RawV6Attr::SdyMesh(axes)), Some(RawV6Attr::Str(nm))) =
                                (self.attrs.get(m_i), self.attrs.get(n_i))
                                && (mesh_name.is_empty() || nm == mesh_name)
                            {
                                return Some(axes.as_slice());
                            }
                            None
                        })
                        .or_else(|| {
                            self.props.iter().find_map(|pv| {
                                let m_i = usize::try_from(*pv.first()?).ok()?;
                                match self.attrs.get(m_i) {
                                    Some(RawV6Attr::SdyMesh(axes)) => Some(axes.as_slice()),
                                    _ => None,
                                }
                            })
                        })?;
                    let mut mesh_axes = Vec::with_capacity(axis_idxs.len());
                    for &ma_idx in axis_idxs {
                        if let Some(RawV6Attr::SdyMeshAxis(nm, sz)) = self.attrs.get(ma_idx) {
                            let sz_u = usize::try_from((*sz).max(1)).unwrap_or(1);
                            mesh_axes.push((nm.clone(), sz_u));
                        }
                    }
                    let mesh = crate::compiler::ast::SdyMeshAttr {
                        name: String::from(mesh_name),
                        axes: mesh_axes,
                        device_ids: Vec::new(),
                    };
                    let mut target_axes = Vec::new();
                    if let Some(RawV6Attr::Array(items)) = self.attrs.get(*axes_attr_idx) {
                        for &item_idx in items {
                            match self.attrs.get(item_idx) {
                                Some(RawV6Attr::AxisRef { name_attr_idx }) => {
                                    if let Some(RawV6Attr::Str(nm) | RawV6Attr::SymRef(nm)) =
                                        self.attrs.get(*name_attr_idx)
                                    {
                                        target_axes.push(nm.clone());
                                    }
                                }
                                Some(RawV6Attr::SdyAxisRef(nm) | RawV6Attr::Str(nm)) => {
                                    target_axes.push(nm.clone());
                                }
                                _ => {}
                            }
                        }
                    }
                    let groups = crate::compiler::ast::expand_mesh_axes_to_replica_groups(
                        &mesh,
                        &target_axes,
                    );
                    let m_cnt = groups.first().map_or(0, Vec::len);
                    if m_cnt > 0 {
                        let g_cnt = groups.len();
                        let rows: Vec<String> = groups
                            .iter()
                            .map(|grp| {
                                let elems = grp
                                    .iter()
                                    .map(usize::to_string)
                                    .collect::<Vec<_>>()
                                    .join(", ");
                                format!("[{elems}]")
                            })
                            .collect();
                        return Some(format!(
                            "replica_groups = dense<[{}]> : tensor<{g_cnt}x{m_cnt}xi64>",
                            rows.join(", ")
                        ));
                    }
                }
                Some(RawV6Attr::DenseElements(ty_idx, _)) => {
                    if let Some(RawV6Type::Tensor(dims, elem_idx)) = self.types.get(*ty_idx)
                        && dims.len() == 2
                        && matches!(self.types.get(*elem_idx), Some(RawV6Type::Int(_, _)))
                    {
                        let g_cnt =
                            usize::try_from(dims.first().copied().unwrap_or(0)).unwrap_or(0);
                        let m_cnt = usize::try_from(dims.get(1).copied().unwrap_or(0)).unwrap_or(0);
                        let expected = g_cnt.saturating_mul(m_cnt);
                        let vals = self.attr_as_i64_vec(attr_idx);
                        if expected > 0 && vals.len() == expected {
                            let rows: Vec<String> = vals
                                .chunks_exact(m_cnt)
                                .map(|chunk| {
                                    let elems = chunk
                                        .iter()
                                        .map(i64::to_string)
                                        .collect::<Vec<_>>()
                                        .join(", ");
                                    format!("[{elems}]")
                                })
                                .collect();
                            return Some(format!(
                                "replica_groups = dense<[{}]> : tensor<{g_cnt}x{m_cnt}xi64>",
                                rows.join(", ")
                            ));
                        }
                    }
                }
                _ => {}
            }
        }
        None
    }

    /// Appends `tf.aliasing_output` and `jax.buffer_donor` attributes from `attrs[d_idx]` into `out_parts`.
    ///
    /// # Arguments
    ///
    /// * `d_idx` - Dictionary attribute index in `self.attrs`.
    /// * `out_parts` - Destination list of formatted argument attribute fragments.
    pub(super) fn append_arg_donation_attrs(&self, d_idx: usize, out_parts: &mut Vec<String>) {
        let Some(RawV6Attr::Dict(pairs)) = self.attrs.get(d_idx) else {
            return;
        };
        for &(k_i, v_i) in pairs {
            let Some(RawV6Attr::Str(ks)) = self.attrs.get(k_i) else {
                continue;
            };
            if ks == "tf.aliasing_output"
                && let Some(alias_idx) = self.attr_as_i64(v_i)
            {
                out_parts.push(format!("tf.aliasing_output = {alias_idx} : i32"));
            } else if ks == "jax.buffer_donor"
                && matches!(
                    self.attrs.get(v_i),
                    Some(RawV6Attr::Int(v)) if *v != 0
                )
            {
                out_parts.push(String::from("jax.buffer_donor = true"));
            }
        }
    }

    /// Formats `types[idx]` into canonical MLIR type syntax (e.g., `"tensor<2x3xf32>"`).
    ///
    /// # Arguments
    ///
    /// * `idx` - Type index in `self.types`.
    /// * `depth` - Recursion guard depth.
    pub(super) fn fmt_type(&self, idx: usize, depth: u8) -> String {
        if depth > 8 {
            return String::from("tensor<f32>");
        }
        match self.types.get(idx) {
            Some(RawV6Type::Int(w, sign)) => match sign {
                2 => format!("ui{w}"),
                _ => format!("i{w}"),
            },
            Some(RawV6Type::Index) => String::from("index"),
            Some(RawV6Type::Token) => String::from("!stablehlo.token"),
            Some(RawV6Type::Float(f)) => String::from(*f),
            Some(RawV6Type::Complex(e)) => format!("complex<{}>", self.fmt_type(*e, depth + 1)),
            Some(RawV6Type::Tensor(dims, elem)) => {
                let el = self.fmt_type(*elem, depth + 1);
                if dims.is_empty() {
                    format!("tensor<{el}>")
                } else {
                    let ds: Vec<String> = dims
                        .iter()
                        .map(|&d| {
                            if d < 0 {
                                String::from("?")
                            } else {
                                d.to_string()
                            }
                        })
                        .collect();
                    format!("tensor<{}x{el}>", ds.join("x"))
                }
            }
            Some(RawV6Type::Tuple(elems)) => {
                let inner: Vec<String> =
                    elems.iter().map(|&e| self.fmt_type(e, depth + 1)).collect();
                format!("tuple<{}>", inner.join(", "))
            }
            Some(RawV6Type::Func(ins, outs)) => {
                let i_s: Vec<String> = ins.iter().map(|&t| self.fmt_type(t, depth + 1)).collect();
                let o_s: Vec<String> = outs.iter().map(|&t| self.fmt_type(t, depth + 1)).collect();
                format!("({}) -> ({})", i_s.join(", "), o_s.join(", "))
            }
            None => String::from("f32"),
        }
    }

    /// Extracts a list of `i64` values from `attrs[idx]` (`DenseArray` or `DenseElements` or `Array`).
    ///
    /// # Arguments
    ///
    /// * `idx` - Attribute index in `self.attrs`.
    pub(super) fn attr_as_i64_vec(&self, idx: usize) -> Vec<i64> {
        match self.attrs.get(idx) {
            Some(RawV6Attr::DenseArray(count, raw)) => {
                if *count == 0 {
                    return Vec::new();
                }
                if raw.len() >= count.saturating_mul(8) {
                    raw.chunks_exact(8)
                        .take(*count)
                        .map(|c| {
                            let mut b = [0_u8; 8];
                            b.copy_from_slice(c);
                            i64::from_le_bytes(b)
                        })
                        .collect()
                } else if raw.len() >= count.saturating_mul(4) {
                    raw.chunks_exact(4)
                        .take(*count)
                        .map(|c| {
                            let mut b = [0_u8; 4];
                            b.copy_from_slice(c);
                            i64::from(i32::from_le_bytes(b))
                        })
                        .collect()
                } else {
                    raw.iter().take(*count).map(|&b| i64::from(b)).collect()
                }
            }
            Some(RawV6Attr::DenseElements(ty_idx, raw)) => {
                let (dims, elem_ty) = match self.types.get(*ty_idx) {
                    Some(RawV6Type::Tensor(ds, e)) => (ds.as_slice(), self.types.get(*e)),
                    other => (&[][..], other),
                };
                let num_elems = dims.iter().fold(1_usize, |acc, &d| {
                    acc.saturating_mul(usize::try_from(d.max(0)).unwrap_or(0))
                });
                let vals: Vec<i64> = match elem_ty {
                    Some(RawV6Type::Int(32, _)) => raw
                        .chunks_exact(4)
                        .map(|c| {
                            let mut b = [0_u8; 4];
                            b.copy_from_slice(c);
                            i64::from(i32::from_le_bytes(b))
                        })
                        .collect(),
                    _ => raw
                        .chunks_exact(8)
                        .map(|c| {
                            let mut b = [0_u8; 8];
                            b.copy_from_slice(c);
                            i64::from_le_bytes(b)
                        })
                        .collect(),
                };
                if vals.len() == 1 && num_elems > 1 {
                    vec![vals.first().copied().unwrap_or(0); num_elems]
                } else if num_elems == 0 {
                    Vec::new()
                } else {
                    vals
                }
            }
            Some(RawV6Attr::Array(items)) => items
                .iter()
                .filter_map(|&i| match self.attrs.get(i) {
                    Some(RawV6Attr::Int(v)) => Some(*v),
                    _ => None,
                })
                .collect(),
            _ => Vec::new(),
        }
    }

    /// Extracts a scalar `i64` from `attrs[idx]`.
    ///
    /// # Arguments
    ///
    /// * `idx` - Attribute index in `self.attrs`.
    pub(super) fn attr_as_i64(&self, idx: usize) -> Option<i64> {
        match self.attrs.get(idx) {
            Some(RawV6Attr::Int(v) | RawV6Attr::Channel(v)) => Some(*v),
            _ => None,
        }
    }

    /// Extracts a `Vec<i64>` from a Section-8 property varint (supporting both direct indices and
    /// `(attr_idx << 1) | 1` optional attribute encodings).
    ///
    /// # Arguments
    ///
    /// * `pv` - Raw property varint value.
    pub(super) fn prop_i64_vec(&self, pv: u64) -> Vec<i64> {
        let direct = usize::try_from(pv)
            .ok()
            .map(|idx| self.attr_as_i64_vec(idx))
            .unwrap_or_default();
        if !direct.is_empty() {
            return direct;
        }
        if (pv & 1) != 0 {
            return usize::try_from(pv >> 1)
                .ok()
                .map(|idx| self.attr_as_i64_vec(idx))
                .unwrap_or_default();
        }
        Vec::new()
    }

    /// Extracts an `i64` scalar from a Section-8 property varint (supporting both direct indices and
    /// `(attr_idx << 1) | 1` optional attribute encodings).
    ///
    /// # Arguments
    ///
    /// * `pv` - Raw property varint value.
    pub(super) fn prop_i64(&self, pv: u64) -> Option<i64> {
        if let Some(v) = usize::try_from(pv)
            .ok()
            .and_then(|idx| self.attr_as_i64(idx))
        {
            return Some(v);
        }
        if (pv & 1) != 0 {
            return usize::try_from(pv >> 1)
                .ok()
                .and_then(|idx| self.attr_as_i64(idx));
        }
        None
    }

    /// Looks up `key` inside a `DictionaryAttr` at `dict_idx`, returning the value's attribute index.
    ///
    /// # Arguments
    ///
    /// * `dict_idx` - Dictionary attribute index in `self.attrs`.
    /// * `key` - Attribute key name to search for.
    pub(super) fn dict_get(&self, dict_idx: usize, key: &str) -> Option<usize> {
        let RawV6Attr::Dict(pairs) = self.attrs.get(dict_idx)? else {
            return None;
        };
        for &(k_idx, v_idx) in pairs {
            if let Some(RawV6Attr::Str(s)) = self.attrs.get(k_idx)
                && s == key
            {
                return Some(v_idx);
            }
        }
        None
    }

    /// Extracts a list of `StableHLO` precision mnemonics (`"DEFAULT"`, `"HIGH"`,
    ///
    /// `"HIGHEST"`) from `attrs[idx]` (`RawV6Attr::Precision` or `RawV6Attr::Array` of `RawV6Attr::Precision`).
    ///
    /// # Arguments
    ///
    /// * `idx` - Attribute index in `self.attrs`.
    pub(super) fn attr_as_precision_vec(&self, idx: usize) -> Vec<&'static str> {
        match self.attrs.get(idx) {
            Some(RawV6Attr::Precision(p)) => vec![*p],
            Some(RawV6Attr::Array(items)) if !items.is_empty() => {
                let precs: Vec<&'static str> = items
                    .iter()
                    .filter_map(|&i| match self.attrs.get(i) {
                        Some(RawV6Attr::Precision(p)) => Some(*p),
                        _ => None,
                    })
                    .collect();
                if precs.len() == items.len() {
                    precs
                } else {
                    Vec::new()
                }
            }
            _ => Vec::new(),
        }
    }

    /// Extracts non-`DEFAULT` contraction precision mnemonics from `prop_vals` or `dict_attr_idx`.
    ///
    /// # Arguments
    ///
    /// * `prop_vals` - Decoded Section-8 property varint slice for the operation.
    /// * `optional_slots` - Property positions using `(attr_idx << 1) | 1` optional encoding.
    /// * `direct_slots` - Property positions using direct `attr_idx` encoding.
    /// * `dict_attr_idx` - Optional Section-2 dictionary attribute index on the operation.
    pub(super) fn extract_precision_config(
        &self,
        prop_vals: &[u64],
        optional_slots: &[usize],
        direct_slots: &[usize],
        dict_attr_idx: Option<usize>,
    ) -> Vec<&'static str> {
        for &slot in direct_slots {
            if let Some(idx) = prop_vals.get(slot).and_then(|&pv| usize::try_from(pv).ok()) {
                let v = self.attr_as_precision_vec(idx);
                if !v.is_empty() {
                    return v;
                }
            }
        }
        for &slot in optional_slots {
            if let Some(&pv) = prop_vals.get(slot)
                && (pv & 1) != 0
            {
                let idx = usize::try_from(pv >> 1).unwrap_or(usize::MAX);
                let v = self.attr_as_precision_vec(idx);
                if !v.is_empty() {
                    return v;
                }
            }
        }
        if let Some(di) = dict_attr_idx
            && let Some(vi) = self
                .dict_get(di, "precision_config")
                .or_else(|| self.dict_get(di, "precision"))
        {
            return self.attr_as_precision_vec(vi);
        }
        Vec::new()
    }

    /// Formats a `DenseElementsAttr` or `DenseSlab` (`attrs[idx]`) into canonical `dense<...>` or
    /// zero-copy `dense_resource<__libtpu_slab_N> : tensor<...>` syntax.
    ///
    /// # Arguments
    ///
    /// * `idx` - Attribute index in `self.attrs`.
    pub(super) fn fmt_dense_elements(&self, idx: usize) -> Option<(String, String)> {
        match self.attrs.get(idx)? {
            RawV6Attr::DenseElements(ty_idx, raw) => {
                let (lit, ty) = self.fmt_dense_payload(*ty_idx, raw);
                Some((format!("dense<{lit}>"), ty))
            }
            RawV6Attr::DenseSlab(ty_idx, slab) => {
                let ty = self.fmt_type(*ty_idx, 0);
                let num_elems = match self.types.get(*ty_idx) {
                    Some(RawV6Type::Tensor(d, _)) => d.iter().fold(1_usize, |acc, &x| {
                        acc.saturating_mul(usize::try_from(x.max(1)).unwrap_or(1))
                    }),
                    _ => 1,
                };
                if num_elems > 1 && slab.len() >= ZERO_COPY_DENSE_SLAB_MIN_BYTES {
                    Some((format!("dense_resource<__libtpu_slab_{idx}>"), ty))
                } else {
                    let (lit, ty_str) = self.fmt_dense_payload(*ty_idx, slab.as_slice());
                    Some((format!("dense<{lit}>"), ty_str))
                }
            }
            _ => None,
        }
    }

    /// Formats a `(ty_idx, raw)` dense tensor payload into `(literal_text, tensor_type_text)`.
    ///
    /// # Arguments
    ///
    /// * `ty_idx` - Shaped type index in `self.types`.
    /// * `raw` - Raw little-endian element payload bytes.
    pub(super) fn fmt_dense_payload(&self, ty_idx: usize, raw: &[u8]) -> (String, String) {
        let ty_str = self.fmt_type(ty_idx, 0);
        let (dims, elem_idx) = match self.types.get(ty_idx) {
            Some(RawV6Type::Tensor(d, e)) => (d.as_slice(), *e),
            _ => (&[][..], 0),
        };
        let num_elems: usize = dims.iter().fold(1_usize, |acc, &d| {
            acc.saturating_mul(usize::try_from(d.max(1)).unwrap_or(1))
        });
        let lit_str = match self.types.get(elem_idx) {
            Some(RawV6Type::Float(fk)) => Self::fmt_dense_float_lit(fk, raw, num_elems),
            Some(RawV6Type::Int(w, sign)) => Self::fmt_dense_int_lit(*w, *sign, raw, num_elems),
            Some(RawV6Type::Index) => Self::fmt_dense_int_lit(64, 0, raw, num_elems),
            _ => String::from("0.0"),
        };
        (lit_str, ty_str)
    }

    /// Formats a dense floating-point payload (`bf16`, `f16`, `f32`, `f64`) into MLIR literal text.
    ///
    /// # Arguments
    ///
    /// * `fk` - Floating-point width mnemonic.
    /// * `raw` - Raw little-endian payload bytes.
    /// * `num_elems` - Logical tensor element count.
    pub(super) fn fmt_dense_float_lit(fk: &str, raw: &[u8], num_elems: usize) -> String {
        let fmt_f32 = |v: f32| -> String {
            if v.is_nan() {
                String::from("0x7FC00000")
            } else if v == f32::INFINITY {
                String::from("0x7F800000")
            } else if v == f32::NEG_INFINITY {
                String::from("0xFF800000")
            } else {
                format!("{v:.8e}")
            }
        };
        let vals: Vec<String> = match fk {
            "bf16" => raw
                .chunks_exact(2)
                .map(|c| {
                    let mut b = [0_u8; 2];
                    b.copy_from_slice(c);
                    fmt_f32(f32::from_bits(u32::from(u16::from_le_bytes(b)) << 16))
                })
                .collect(),
            "f16" => raw
                .chunks_exact(2)
                .map(|c| {
                    let mut b = [0_u8; 2];
                    b.copy_from_slice(c);
                    fmt_f32(half::f16::from_le_bytes(b).to_f32())
                })
                .collect(),
            "f64" => raw
                .chunks_exact(8)
                .map(|c| {
                    let mut b = [0_u8; 8];
                    b.copy_from_slice(c);
                    let v = f64::from_le_bytes(b);
                    if v.is_nan() {
                        String::from("0x7FC00000")
                    } else if v == f64::INFINITY {
                        String::from("0x7F800000")
                    } else if v == f64::NEG_INFINITY {
                        String::from("0xFF800000")
                    } else {
                        format!("{v:.12e}")
                    }
                })
                .collect(),
            _ => raw
                .chunks_exact(4)
                .map(|c| {
                    let mut b = [0_u8; 4];
                    b.copy_from_slice(c);
                    fmt_f32(f32::from_le_bytes(b))
                })
                .collect(),
        };
        if vals.len() <= 1 || num_elems <= 1 {
            vals.first().cloned().unwrap_or_else(|| String::from("0.0"))
        } else {
            format!("[{}]", vals.join(", "))
        }
    }

    /// Formats a dense integer payload (`i1`, `i8`/`ui8`, `i16`/`ui16`, `i32`/`ui32`, `i64`/`ui64`) into MLIR literal text.
    ///
    /// # Arguments
    ///
    /// * `width` - Integer bit width.
    /// * `sign` - Signedness tag (`2` for unsigned `ui*`).
    /// * `raw` - Raw little-endian payload bytes.
    /// * `num_elems` - Logical tensor element count.
    pub(super) fn fmt_dense_int_lit(width: u32, sign: u8, raw: &[u8], num_elems: usize) -> String {
        if width == 1 {
            let b0 = raw.first().copied().unwrap_or(0) & 1;
            return if b0 != 0 {
                String::from("true")
            } else {
                String::from("false")
            };
        }
        let vals: Vec<String> = match width {
            8 => raw
                .iter()
                .map(|&b| {
                    if sign == 2 {
                        b.to_string()
                    } else {
                        #[allow(clippy::cast_possible_wrap)]
                        let s = b as i8;
                        s.to_string()
                    }
                })
                .collect(),
            16 => raw
                .chunks_exact(2)
                .map(|c| {
                    let mut b = [0_u8; 2];
                    b.copy_from_slice(c);
                    if sign == 2 {
                        u16::from_le_bytes(b).to_string()
                    } else {
                        i16::from_le_bytes(b).to_string()
                    }
                })
                .collect(),
            32 => raw
                .chunks_exact(4)
                .map(|c| {
                    let mut b = [0_u8; 4];
                    b.copy_from_slice(c);
                    if sign == 2 {
                        u32::from_le_bytes(b).to_string()
                    } else {
                        i32::from_le_bytes(b).to_string()
                    }
                })
                .collect(),
            _ => raw
                .chunks_exact(8)
                .map(|c| {
                    let mut b = [0_u8; 8];
                    b.copy_from_slice(c);
                    if sign == 2 {
                        u64::from_le_bytes(b).to_string()
                    } else {
                        i64::from_le_bytes(b).to_string()
                    }
                })
                .collect(),
        };
        if vals.len() <= 1 || num_elems <= 1 {
            vals.first().cloned().unwrap_or_else(|| String::from("0"))
        } else {
            format!("[{}]", vals.join(", "))
        }
    }
}
