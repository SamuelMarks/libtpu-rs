//! Parallel byte copy helpers, `xla_tpu_rem_f32`, and `TypedRegisterSlot` promotion methods.
#![allow(clippy::redundant_pub_crate)]

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

/// Byte threshold (`8 MiB`) above which contiguous buffer copies partition across [`super::emulator::active_gemm_worker_pool`].
pub(crate) const PARALLEL_MEMCPY_THRESHOLD_BYTES: usize = 8 * 1024 * 1024;

/// Copies `copy_len = src.len().min(dst.len())` bytes from `src` into `dst`,
///
/// partitioning `>= 8 MiB` transfers across [`super::emulator::active_gemm_worker_pool`] so multi-hundred-megabyte first-touch page faults and DRAM transfers saturate all local socket memory channels.
///
/// # Arguments
///
/// * `src` - Source byte slice.
/// * `dst` - Destination mutable byte slice.
pub(crate) fn copy_bytes_parallel_fast(src: &[u8], dst: &mut [u8]) {
    let n = src.len().min(dst.len());
    if n == 0 {
        return;
    }
    if n >= PARALLEL_MEMCPY_THRESHOLD_BYTES {
        let src_base = src.as_ptr() as usize;
        let dst_base = dst.as_mut_ptr() as usize;
        active_gemm_worker_pool().execute_parallel_items(n, 1_048_576, |start, cnt| {
            let len = cnt.min(n.saturating_sub(start));
            // SAFETY: Each `(start, len)` chunk is disjoint and bounded within `[0..n)` of `src` and `dst`.
            let (s_sub, d_sub) = unsafe {
                (
                    std::slice::from_raw_parts((src_base as *const u8).add(start), len),
                    std::slice::from_raw_parts_mut((dst_base as *mut u8).add(start), len),
                )
            };
            emulator::simd_microkernels::stream_copy_bytes_chunk(s_sub, d_sub);
        });
    } else {
        let s_sub = src.get(..n).unwrap_or(&[]);
        let d_sub = dst.get_mut(..n).unwrap_or(&mut []);
        d_sub.copy_from_slice(s_sub);
    }
}

/// Evaluates `F32` remainder matching XLA-TPU VPU reciprocal-multiply truncation (`x - trunc(x * (1.0 / y)) * y`) with exact domain bounds wrapping (`|r| < |y|`) and
///
/// IEEE-754 `NaN`/`Inf`/`0` fallback.
///
/// # Arguments
///
/// * `x` - Dividend scalar (`f32`).
/// * `y` - Divisor scalar (`f32`).
#[inline]
#[must_use]
#[allow(clippy::suboptimal_flops)]
pub(crate) fn xla_tpu_rem_f32(x: f32, y: f32) -> f32 {
    if !x.is_finite() || !y.is_finite() || y == 0.0_f32 {
        return x % y;
    }
    let ay = y.abs();
    if ay < 1.0e-30_f32 {
        return x % y;
    }
    let inv_y = 1.0_f32 / y;
    let q = (x * inv_y).trunc();
    if !q.is_finite() {
        return x % y;
    }
    let mut r = x - q * y;
    if r.abs() >= ay {
        r -= ay.copysign(r);
    }
    r
}

/// Copies little-endian bytes from `raw` into a typed `Pod` slice `dst`.
///
/// # Arguments
///
/// * `raw` - Source little-endian byte slice.
/// * `dst` - Destination mutable `Pod` element slice.
#[inline]
pub(super) fn copy_le_bytes_to_pod<T: bytemuck::Pod>(raw: &[u8], dst: &mut [T]) {
    let byte_dst = bytemuck::cast_slice_mut::<T, u8>(dst);
    copy_bytes_parallel_fast(raw, byte_dst);
}

impl TypedRegisterSlot {
    /// Returns the underlying byte slice if `self` is [`Self::Bytes`], or `&[]` otherwise.
    #[inline]
    #[must_use]
    pub fn as_bytes_slice(&self) -> &[u8] {
        match self {
            Self::Bytes(v) => v.as_slice(),
            _ => &[],
        }
    }

    /// Views the backing buffer of any [`TypedRegisterSlot`] variant directly as a zero-copy
    /// native little-endian byte slice (`&[u8]`) without reallocating or copying.
    #[inline]
    #[must_use]
    pub fn as_le_bytes_slice(&self) -> &[u8] {
        match self {
            Self::Bytes(v) => v.as_slice(),
            Self::F32(v) => bytemuck::cast_slice::<f32, u8>(v),
            Self::F64(v) => bytemuck::cast_slice::<f64, u8>(v),
            Self::I32(v) => bytemuck::cast_slice::<i32, u8>(v),
            Self::U32(v) => bytemuck::cast_slice::<u32, u8>(v),
            Self::I64(v) => bytemuck::cast_slice::<i64, u8>(v),
        }
    }

    /// Returns the underlying `f32` slice if `self` is [`Self::F32`], or `&[]` otherwise.
    #[inline]
    #[must_use]
    pub fn as_f32_slice(&self) -> &[f32] {
        match self {
            Self::F32(v) => v.as_slice(),
            _ => &[],
        }
    }

    /// Returns the underlying `f64` slice if `self` is [`Self::F64`], or `&[]` otherwise.
    #[inline]
    #[must_use]
    pub fn as_f64_slice(&self) -> &[f64] {
        match self {
            Self::F64(v) => v.as_slice(),
            _ => &[],
        }
    }

    /// Returns the underlying `i32` slice if `self` is [`Self::I32`], or `&[]` otherwise.
    #[inline]
    #[must_use]
    pub fn as_i32_slice(&self) -> &[i32] {
        match self {
            Self::I32(v) => v.as_slice(),
            _ => &[],
        }
    }

    /// Returns the underlying `u32` slice if `self` is [`Self::U32`], or `&[]` otherwise.
    #[inline]
    #[must_use]
    pub fn as_u32_slice(&self) -> &[u32] {
        match self {
            Self::U32(v) => v.as_slice(),
            _ => &[],
        }
    }

    /// Returns the underlying `i64` slice if `self` is [`Self::I64`], or `&[]` otherwise.
    #[inline]
    #[must_use]
    pub fn as_i64_slice(&self) -> &[i64] {
        match self {
            Self::I64(v) => v.as_slice(),
            _ => &[],
        }
    }

    /// Returns `true` if the backing lane or byte vector is empty.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        match self {
            Self::Bytes(v) => v.is_empty(),
            Self::F32(v) => v.is_empty(),
            Self::F64(v) => v.is_empty(),
            Self::I32(v) => v.is_empty(),
            Self::U32(v) => v.is_empty(),
            Self::I64(v) => v.is_empty(),
        }
    }

    /// Reads the leading scalar lane of this [`TypedRegisterSlot`] as `i64` in `O(1)` without serializing bytes or allocating intermediate vectors (accelerating
    ///
    /// `Case`/`Switch` selectors).
    ///
    /// # Arguments
    ///
    /// * `elem_ty` - Declared selector [`ElementType`] used when `self` stores raw little-endian bytes.
    #[inline]
    #[must_use]
    #[allow(clippy::cast_possible_truncation)]
    pub fn first_i64_scalar(&self, elem_ty: ElementType) -> i64 {
        match self {
            Self::I32(v) => i64::from(v.first().copied().unwrap_or(0)),
            Self::I64(v) => v.first().copied().unwrap_or(0),
            Self::U32(v) => i64::from(v.first().copied().unwrap_or(0)),
            Self::F32(v) => v.first().copied().unwrap_or(0.0) as i64,
            Self::F64(v) => v.first().copied().unwrap_or(0.0) as i64,
            Self::Bytes(b) => match elem_ty {
                ElementType::Pred | ElementType::U8 => i64::from(b.first().copied().unwrap_or(0)),
                ElementType::S8 => {
                    #[allow(clippy::cast_possible_wrap)]
                    let v = b.first().copied().unwrap_or(0) as i8;
                    i64::from(v)
                }
                ElementType::S16 => b
                    .get(..2)
                    .and_then(|s| <[u8; 2]>::try_from(s).ok())
                    .map_or(0, |arr| i64::from(i16::from_le_bytes(arr))),
                ElementType::U16 => b
                    .get(..2)
                    .and_then(|s| <[u8; 2]>::try_from(s).ok())
                    .map_or(0, |arr| i64::from(u16::from_le_bytes(arr))),
                ElementType::U32 => b
                    .get(..4)
                    .and_then(|s| <[u8; 4]>::try_from(s).ok())
                    .map_or(0, |arr| i64::from(u32::from_le_bytes(arr))),
                ElementType::S64 | ElementType::U64 => b
                    .get(..8)
                    .and_then(|s| <[u8; 8]>::try_from(s).ok())
                    .map_or(0, i64::from_le_bytes),
                _ => b
                    .get(..4)
                    .and_then(|s| <[u8; 4]>::try_from(s).ok())
                    .map_or(0, |arr| i64::from(i32::from_le_bytes(arr))),
            },
        }
    }

    /// Serializes this [`TypedRegisterSlot`] into its canonical little-endian `Vec<u8>`.
    #[must_use]
    pub fn to_le_bytes_vec(&self) -> Vec<u8> {
        match self {
            Self::Bytes(b) => b.clone(),
            Self::F32(v) => bytemuck::cast_slice::<f32, u8>(v).to_vec(),
            Self::F64(v) => bytemuck::cast_slice::<f64, u8>(v).to_vec(),
            Self::I32(v) => bytemuck::cast_slice::<i32, u8>(v).to_vec(),
            Self::U32(v) => bytemuck::cast_slice::<u32, u8>(v).to_vec(),
            Self::I64(v) => bytemuck::cast_slice::<i64, u8>(v).to_vec(),
        }
    }

    /// Serializes this [`TypedRegisterSlot`] into a pooled little-endian `Vec<u8>` from `pool`.
    ///
    /// # Arguments
    ///
    /// * `pool` - [`ExecutionScratchPool`] providing destination byte buffer capacity.
    #[must_use]
    pub fn to_le_bytes_pooled(&self, pool: &mut ExecutionScratchPool) -> Vec<u8> {
        match self {
            Self::Bytes(b) => {
                if b.len() >= PARALLEL_MEMCPY_THRESHOLD_BYTES {
                    let mut out = take_large_hbm_slab_for_overwrite(b.len());
                    copy_bytes_parallel_fast(b, &mut out);
                    out
                } else {
                    let mut out = pool.take_bytes(b.len());
                    out.extend_from_slice(b);
                    out
                }
            }
            Self::F32(v) => {
                let raw = bytemuck::cast_slice::<f32, u8>(v);
                if raw.len() >= PARALLEL_MEMCPY_THRESHOLD_BYTES {
                    let mut out = take_large_hbm_slab_for_overwrite(raw.len());
                    copy_bytes_parallel_fast(raw, &mut out);
                    out
                } else {
                    let mut out = pool.take_bytes(raw.len());
                    out.extend_from_slice(raw);
                    out
                }
            }
            Self::F64(v) => {
                let raw = bytemuck::cast_slice::<f64, u8>(v);
                let mut out = pool.take_bytes(raw.len());
                out.extend_from_slice(raw);
                out
            }
            Self::I32(v) => {
                let raw = bytemuck::cast_slice::<i32, u8>(v);
                if raw.len() >= PARALLEL_MEMCPY_THRESHOLD_BYTES {
                    let mut out = take_large_hbm_slab_for_overwrite(raw.len());
                    copy_bytes_parallel_fast(raw, &mut out);
                    out
                } else {
                    let mut out = pool.take_bytes(raw.len());
                    out.extend_from_slice(raw);
                    out
                }
            }
            Self::U32(v) => {
                let raw = bytemuck::cast_slice::<u32, u8>(v);
                if raw.len() >= PARALLEL_MEMCPY_THRESHOLD_BYTES {
                    let mut out = take_large_hbm_slab_for_overwrite(raw.len());
                    copy_bytes_parallel_fast(raw, &mut out);
                    out
                } else {
                    let mut out = pool.take_bytes(raw.len());
                    out.extend_from_slice(raw);
                    out
                }
            }
            Self::I64(v) => {
                let raw = bytemuck::cast_slice::<i64, u8>(v);
                let mut out = pool.take_bytes(raw.len());
                out.extend_from_slice(raw);
                out
            }
        }
    }

    /// Consumes this [`TypedRegisterSlot`], returning its little-endian `Vec<u8>` (zero-copy for
    /// `Self::Bytes`) and recycling any typed scratch vector back into `pool`.
    ///
    /// # Arguments
    ///
    /// * `pool` - [`ExecutionScratchPool`] receiving recycled typed vectors and providing byte buffers.
    #[must_use]
    pub fn into_le_bytes_vec(self, pool: &mut ExecutionScratchPool) -> Vec<u8> {
        if let Self::Bytes(b) = self {
            b
        } else {
            let bytes = self.to_le_bytes_pooled(pool);
            pool.recycle_slot(self);
            bytes
        }
    }

    /// Promotes this slot in-place into `Self::Bytes` if currently holding a typed vector.
    ///
    /// # Arguments
    ///
    /// * `pool` - [`ExecutionScratchPool`] receiving recycled typed vectors.
    pub fn ensure_bytes_in_place(&mut self, pool: &mut ExecutionScratchPool) {
        if !matches!(self, Self::Bytes(_)) {
            let old = std::mem::take(self);
            *self = Self::Bytes(old.into_le_bytes_vec(pool));
        }
    }

    /// Clones this [`TypedRegisterSlot`] using pre-allocated scratch buffers from `pool`.
    ///
    /// # Arguments
    ///
    /// * `pool` - [`ExecutionScratchPool`] providing destination vector capacity.
    #[must_use]
    pub fn clone_pooled(&self, pool: &mut ExecutionScratchPool) -> Self {
        match self {
            Self::Bytes(b) => {
                if b.len() >= PARALLEL_MEMCPY_THRESHOLD_BYTES {
                    Self::Bytes(emulator::copy_slice_to_uninit_large_hbm_slab(b))
                } else {
                    let mut out = pool.take_bytes(b.len());
                    out.extend_from_slice(b);
                    Self::Bytes(out)
                }
            }
            Self::F32(v) => {
                let mut out = pool.take_f32(v.len());
                out.extend_from_slice(v);
                Self::F32(out)
            }
            Self::F64(v) => {
                let mut out = pool.take_f64(v.len());
                out.extend_from_slice(v);
                Self::F64(out)
            }
            Self::I32(v) => {
                let mut out = pool.take_i32(v.len());
                out.extend_from_slice(v);
                Self::I32(out)
            }
            Self::U32(v) => {
                let mut out = pool.take_u32(v.len());
                out.extend_from_slice(v);
                Self::U32(out)
            }
            Self::I64(v) => {
                let mut out = pool.take_i64(v.len());
                out.extend_from_slice(v);
                Self::I64(out)
            }
        }
    }

    /// Returns `true` if any element or byte in this slot is non-zero (boolean `While` / `Conditional` truthiness).
    #[must_use]
    pub fn is_truthy(&self) -> bool {
        match self {
            Self::Bytes(b) => b.iter().any(|&v| v != 0),
            Self::F32(v) => v.iter().any(|&x| x != 0.0),
            Self::F64(v) => v.iter().any(|&x| x != 0.0),
            Self::I32(v) => v.iter().any(|&x| x != 0),
            Self::U32(v) => v.iter().any(|&x| x != 0),
            Self::I64(v) => v.iter().any(|&x| x != 0),
        }
    }

    /// Promotes this slot in-place into `Self::F32` when backed by 4-byte-aligned `Bytes`, `U32`, or `I32`.
    ///
    /// # Arguments
    ///
    /// * `pool` - [`ExecutionScratchPool`] providing `Vec<f32>` capacity.
    pub fn promote_to_f32_in_place(&mut self, pool: &mut ExecutionScratchPool) -> bool {
        match std::mem::take(self) {
            Self::F32(v) => {
                *self = Self::F32(v);
                true
            }
            Self::U32(old) if !old.is_empty() => {
                let mut out = pool.take_f32(old.len());
                out.extend(old.iter().copied().map(f32::from_bits));
                pool.recycle_u32(old);
                *self = Self::F32(out);
                true
            }
            Self::I32(old) if !old.is_empty() => {
                let mut out = pool.take_f32(old.len());
                #[allow(clippy::cast_sign_loss)]
                out.extend(old.iter().map(|&x| f32::from_bits(x as u32)));
                pool.recycle_i32(old);
                *self = Self::F32(out);
                true
            }
            Self::Bytes(raw) if !raw.is_empty() && (raw.len() % 4) == 0 => {
                let n = raw.len() / 4;
                let mut vec_f32 = pool.take_zeroed_f32(n);
                copy_le_bytes_to_pod(&raw, &mut vec_f32);
                pool.recycle_bytes(raw);
                *self = Self::F32(vec_f32);
                true
            }
            other => {
                *self = other;
                false
            }
        }
    }

    /// Promotes this slot in-place into `Self::F64` when backed by 8-byte-aligned `Bytes` or `I64`.
    ///
    /// # Arguments
    ///
    /// * `pool` - [`ExecutionScratchPool`] providing `Vec<f64>` capacity.
    pub fn promote_to_f64_in_place(&mut self, pool: &mut ExecutionScratchPool) -> bool {
        match std::mem::take(self) {
            Self::F64(v) => {
                *self = Self::F64(v);
                true
            }
            Self::I64(old) if !old.is_empty() => {
                let mut out = pool.take_f64(old.len());
                #[allow(clippy::cast_sign_loss)]
                out.extend(old.iter().map(|&x| f64::from_bits(x as u64)));
                pool.recycle_i64(old);
                *self = Self::F64(out);
                true
            }
            Self::Bytes(raw) if !raw.is_empty() && (raw.len() % 8) == 0 => {
                let n = raw.len() / 8;
                let mut vec_f64 = pool.take_f64(n);
                vec_f64.resize(n, 0.0_f64);
                copy_le_bytes_to_pod(&raw, &mut vec_f64);
                pool.recycle_bytes(raw);
                *self = Self::F64(vec_f64);
                true
            }
            other => {
                *self = other;
                false
            }
        }
    }

    /// Promotes this slot in-place into `Self::I32` when backed by 4-byte-aligned `Bytes`, `U32`, or `F32`.
    ///
    /// # Arguments
    ///
    /// * `pool` - [`ExecutionScratchPool`] providing `Vec<i32>` capacity.
    pub fn promote_to_i32_in_place(&mut self, pool: &mut ExecutionScratchPool) -> bool {
        match std::mem::take(self) {
            Self::I32(v) => {
                *self = Self::I32(v);
                true
            }
            Self::U32(old) if !old.is_empty() => {
                let mut out = pool.take_i32(old.len());
                #[allow(clippy::cast_possible_wrap)]
                out.extend(old.iter().map(|&x| x as i32));
                pool.recycle_u32(old);
                *self = Self::I32(out);
                true
            }
            Self::F32(old) if !old.is_empty() => {
                let mut out = pool.take_i32(old.len());
                #[allow(clippy::cast_possible_wrap)]
                out.extend(old.iter().map(|&x| x.to_bits() as i32));
                pool.recycle_f32(old);
                *self = Self::I32(out);
                true
            }
            Self::Bytes(raw) if !raw.is_empty() && (raw.len() % 4) == 0 => {
                let n = raw.len() / 4;
                let mut vec_i32 = pool.take_zeroed_i32(n);
                copy_le_bytes_to_pod(&raw, &mut vec_i32);
                pool.recycle_bytes(raw);
                *self = Self::I32(vec_i32);
                true
            }
            other => {
                *self = other;
                false
            }
        }
    }

    /// Promotes this slot in-place into `Self::U32` when backed by 4-byte-aligned `Bytes`, `I32`, or `F32`.
    ///
    /// # Arguments
    ///
    /// * `pool` - [`ExecutionScratchPool`] providing `Vec<u32>` capacity.
    pub fn promote_to_u32_in_place(&mut self, pool: &mut ExecutionScratchPool) -> bool {
        match std::mem::take(self) {
            Self::U32(v) => {
                *self = Self::U32(v);
                true
            }
            Self::I32(old) if !old.is_empty() => {
                let mut out = pool.take_u32(old.len());
                #[allow(clippy::cast_sign_loss)]
                out.extend(old.iter().map(|&x| x as u32));
                pool.recycle_i32(old);
                *self = Self::U32(out);
                true
            }
            Self::F32(old) if !old.is_empty() => {
                let mut out = pool.take_u32(old.len());
                out.extend(old.iter().copied().map(f32::to_bits));
                pool.recycle_f32(old);
                *self = Self::U32(out);
                true
            }
            Self::Bytes(raw) if !raw.is_empty() && (raw.len() % 4) == 0 => {
                let n = raw.len() / 4;
                let mut vec_u32 = pool.take_zeroed_u32(n);
                copy_le_bytes_to_pod(&raw, &mut vec_u32);
                pool.recycle_bytes(raw);
                *self = Self::U32(vec_u32);
                true
            }
            other => {
                *self = other;
                false
            }
        }
    }

    /// Promotes this slot in-place into `Self::I64` when backed by 8-byte-aligned `Bytes` or `F64`.
    ///
    /// # Arguments
    ///
    /// * `pool` - [`ExecutionScratchPool`] providing `Vec<i64>` capacity.
    pub fn promote_to_i64_in_place(&mut self, pool: &mut ExecutionScratchPool) -> bool {
        match std::mem::take(self) {
            Self::I64(v) => {
                *self = Self::I64(v);
                true
            }
            Self::F64(old) if !old.is_empty() => {
                let mut out = pool.take_i64(old.len());
                #[allow(clippy::cast_possible_wrap)]
                out.extend(old.iter().map(|&x| x.to_bits() as i64));
                pool.recycle_f64(old);
                *self = Self::I64(out);
                true
            }
            Self::Bytes(raw) if !raw.is_empty() && (raw.len() % 8) == 0 => {
                let n = raw.len() / 8;
                let mut vec_i64 = pool.take_i64(n);
                vec_i64.resize(n, 0_i64);
                copy_le_bytes_to_pod(&raw, &mut vec_i64);
                pool.recycle_bytes(raw);
                *self = Self::I64(vec_i64);
                true
            }
            other => {
                *self = other;
                false
            }
        }
    }
}
