//! Architectural `TensorCore` VLIW execution state machine ([`TpuCoreVmState`] / [`DeepSeaVm`]).

use super::{FusedExtInputView, SimulatedTpuHal, StridedReductionPlan};
use crate::compiler::{CompiledProgram, TpuInstructionBundle};
use crate::error::{LibTpuError, LibTpuResult};
use crate::types::{CollectiveReductionOp, ElementType};
use std::cell::RefCell;
use std::collections::BTreeMap;

/// Maximum number of recycled typed vectors retained per lane type in [`ExecutionScratchPool`].
const MAX_SCRATCH_POOL_VECS: usize = 32;

/// Maximum capacity in bytes (`16 MiB`) for a vector retained in [`ExecutionScratchPool`].
const MAX_SCRATCH_RETAIN_BYTES: usize = 16 * 1024 * 1024;

/// Strongly-typed VM register slot (`TypedRegisterSlot`) holding native typed lane vectors
/// across producer-consumer instruction chains without intermediate `u8 <-> f64` round-trips.
#[derive(Debug, Clone, PartialEq)]
pub enum TypedRegisterSlot {
    /// Raw little-endian byte buffer representation (`Vec<u8>`).
    Bytes(Vec<u8>),
    /// Native 32-bit IEEE-754 floating-point lane buffer (`Vec<f32>`, used for `F32` and `Bf16`).
    F32(Vec<f32>),
    /// Native 64-bit IEEE-754 floating-point lane buffer (`Vec<f64>`).
    F64(Vec<f64>),
    /// Native 32-bit signed integer lane buffer (`Vec<i32>`).
    I32(Vec<i32>),
    /// Native 32-bit unsigned integer lane buffer (`Vec<u32>`).
    U32(Vec<u32>),
    /// Native 64-bit signed integer lane buffer (`Vec<i64>`).
    I64(Vec<i64>),
}

impl Default for TypedRegisterSlot {
    fn default() -> Self {
        Self::Bytes(Vec::new())
    }
}

/// Rounds an `f32` scalar to IEEE-754 round-to-nearest-even `bf16` 16-bit bits.
///
/// # Arguments
///
/// * `val` - Input 32-bit IEEE-754 float value.
#[inline]
#[allow(clippy::cast_possible_truncation)]
const fn f32_to_bf16_bits_rne(val: f32) -> u16 {
    if val.is_nan() {
        0x7FC0_u16
    } else {
        let bits = val.to_bits();
        let rounded = bits.wrapping_add(0x7FFF + ((bits >> 16) & 1));
        (rounded >> 16) as u16
    }
}

/// RAII byte buffer holding a memoized stationary `Slice` output registered via
/// [`super::emulator::core_engine::refresh_slab_token`] so downstream contractions hit
/// `PackedPanelCache` / `TLS_PACKED_PANEL_L1` without re-slicing or re-packing.
#[derive(Debug)]
struct RegisteredStationarySlice(Vec<u8>);

impl RegisteredStationarySlice {
    /// Registers `bytes` in the immutable HBM slab token table and returns a managed wrapper.
    ///
    /// # Arguments
    ///
    /// * `bytes` - Evaluated stationary `Slice` byte buffer.
    fn new(bytes: Vec<u8>) -> Self {
        super::emulator::core_engine::refresh_slab_token(&bytes);
        Self(bytes)
    }

    /// Borrows the underlying byte slice.
    #[inline]
    fn as_slice(&self) -> &[u8] {
        self.0.as_slice()
    }
}

impl Drop for RegisteredStationarySlice {
    fn drop(&mut self) {
        super::emulator::core_engine::remove_slab_token(&self.0);
    }
}

/// Thread-local memoized stationary `Slice` cache entry `((program_hash64, src_slab_tok, bundle_idx), slice_rc)`.
type StationarySliceCacheSlot = Option<((u64, u64, usize), std::rc::Rc<RegisteredStationarySlice>)>;

/// Maximum output byte size (`256 KiB`) eligible for stationary `Slice` memoization.
const MAX_MEMOIZED_STATIONARY_SLICE_BYTES: usize = 262_144;

/// Thread-local reusable vector arena (`ExecutionScratchPool`) eliminating per-instruction heap
/// allocations across [`TpuCoreVmState::execute_compiled_program`].
#[derive(Debug, Default)]
pub struct ExecutionScratchPool {
    /// Recycled `Vec<u8>` buffers.
    bytes: Vec<Vec<u8>>,
    /// Recycled `Vec<f32>` buffers.
    f32s: Vec<Vec<f32>>,
    /// Recycled `Vec<f64>` buffers.
    f64s: Vec<Vec<f64>>,
    /// Recycled `Vec<i32>` buffers.
    i32s: Vec<Vec<i32>>,
    /// Recycled `Vec<u32>` buffers.
    u32s: Vec<Vec<u32>>,
    /// Recycled `Vec<i64>` buffers.
    i64s: Vec<Vec<i64>>,
    /// Persistent L1 strip-mining local register buffer for [`crate::compiler::FusedElementwiseDag`].
    strip_scratch: Vec<f32>,
}

thread_local! {
    /// Per-thread [`ExecutionScratchPool`] reused across VM program executions.
    static THREAD_EXECUTION_SCRATCH_POOL: RefCell<ExecutionScratchPool> =
        const { RefCell::new(ExecutionScratchPool::new()) };
    /// Per-thread monotonic acquisition counter (`!Drop` native TLS fast-path).
    static THREAD_SCRATCH_POOL_ACQUISITIONS: std::cell::Cell<u64> =
        const { std::cell::Cell::new(0) };
}

impl ExecutionScratchPool {
    /// Creates an empty [`ExecutionScratchPool`].
    #[must_use]
    pub const fn new() -> Self {
        Self {
            bytes: Vec::new(),
            f32s: Vec::new(),
            f64s: Vec::new(),
            i32s: Vec::new(),
            u32s: Vec::new(),
            i64s: Vec::new(),
            strip_scratch: Vec::new(),
        }
    }

    /// Invokes `f` with mutable access to the current thread's [`ExecutionScratchPool`].
    ///
    /// # Arguments
    ///
    /// * `f` - Closure receiving `&mut ExecutionScratchPool`.
    pub fn with_thread_local<R, F: FnOnce(&mut Self) -> R>(f: F) -> R {
        THREAD_SCRATCH_POOL_ACQUISITIONS.with(|c| c.set(c.get().wrapping_add(1)));
        THREAD_EXECUTION_SCRATCH_POOL.with(|cell| f(&mut cell.borrow_mut()))
    }

    /// Takes a cleared `Vec<u8>` with at least `min_cap` capacity from the pool.
    ///
    /// # Arguments
    ///
    /// * `min_cap` - Minimum byte capacity required.
    #[must_use]
    pub fn take_bytes(&mut self, min_cap: usize) -> Vec<u8> {
        self.bytes.pop().map_or_else(
            || Vec::with_capacity(min_cap),
            |mut v| {
                v.clear();
                if v.capacity() < min_cap {
                    v.reserve(min_cap - v.len());
                }
                v
            },
        )
    }

    /// Returns a `Vec<u8>` buffer to the pool if under retention limits.
    ///
    /// # Arguments
    ///
    /// * `v` - Byte vector to recycle.
    pub fn recycle_bytes(&mut self, mut v: Vec<u8>) {
        if v.capacity() > 0
            && v.capacity() <= MAX_SCRATCH_RETAIN_BYTES
            && self.bytes.len() < MAX_SCRATCH_POOL_VECS
        {
            v.clear();
            self.bytes.push(v);
        } else {
            super::emulator::recycle_large_hbm_slab(v);
        }
    }

    /// Takes a cleared `Vec<f32>` with at least `min_cap` element capacity from the pool.
    ///
    /// # Arguments
    ///
    /// * `min_cap` - Minimum `f32` element capacity required.
    #[must_use]
    pub fn take_f32(&mut self, min_cap: usize) -> Vec<f32> {
        self.f32s.pop().map_or_else(
            || Vec::with_capacity(min_cap),
            |mut v| {
                v.clear();
                if v.capacity() < min_cap {
                    v.reserve(min_cap - v.len());
                }
                v
            },
        )
    }

    /// Returns a `Vec<f32>` buffer to the pool if under retention limits.
    ///
    /// # Arguments
    ///
    /// * `v` - `f32` vector to recycle.
    pub fn recycle_f32(&mut self, mut v: Vec<f32>) {
        if v.capacity() > 0
            && v.capacity().saturating_mul(4) <= MAX_SCRATCH_RETAIN_BYTES
            && self.f32s.len() < MAX_SCRATCH_POOL_VECS
        {
            v.clear();
            self.f32s.push(v);
        }
    }

    /// Takes a cleared `Vec<f64>` with at least `min_cap` element capacity from the pool.
    ///
    /// # Arguments
    ///
    /// * `min_cap` - Minimum `f64` element capacity required.
    #[must_use]
    pub fn take_f64(&mut self, min_cap: usize) -> Vec<f64> {
        self.f64s.pop().map_or_else(
            || Vec::with_capacity(min_cap),
            |mut v| {
                v.clear();
                if v.capacity() < min_cap {
                    v.reserve(min_cap - v.len());
                }
                v
            },
        )
    }

    /// Returns a `Vec<f64>` buffer to the pool if under retention limits.
    ///
    /// # Arguments
    ///
    /// * `v` - `f64` vector to recycle.
    pub fn recycle_f64(&mut self, mut v: Vec<f64>) {
        if v.capacity() > 0
            && v.capacity().saturating_mul(8) <= MAX_SCRATCH_RETAIN_BYTES
            && self.f64s.len() < MAX_SCRATCH_POOL_VECS
        {
            v.clear();
            self.f64s.push(v);
        }
    }

    /// Takes a cleared `Vec<i32>` with at least `min_cap` element capacity from the pool.
    ///
    /// # Arguments
    ///
    /// * `min_cap` - Minimum `i32` element capacity required.
    #[must_use]
    pub fn take_i32(&mut self, min_cap: usize) -> Vec<i32> {
        self.i32s.pop().map_or_else(
            || Vec::with_capacity(min_cap),
            |mut v| {
                v.clear();
                if v.capacity() < min_cap {
                    v.reserve(min_cap - v.len());
                }
                v
            },
        )
    }

    /// Returns a `Vec<i32>` buffer to the pool if under retention limits.
    ///
    /// # Arguments
    ///
    /// * `v` - `i32` vector to recycle.
    pub fn recycle_i32(&mut self, mut v: Vec<i32>) {
        if v.capacity() > 0
            && v.capacity().saturating_mul(4) <= MAX_SCRATCH_RETAIN_BYTES
            && self.i32s.len() < MAX_SCRATCH_POOL_VECS
        {
            v.clear();
            self.i32s.push(v);
        }
    }

    /// Takes a cleared `Vec<u32>` with at least `min_cap` element capacity from the pool.
    ///
    /// # Arguments
    ///
    /// * `min_cap` - Minimum `u32` element capacity required.
    #[must_use]
    pub fn take_u32(&mut self, min_cap: usize) -> Vec<u32> {
        self.u32s.pop().map_or_else(
            || Vec::with_capacity(min_cap),
            |mut v| {
                v.clear();
                if v.capacity() < min_cap {
                    v.reserve(min_cap - v.len());
                }
                v
            },
        )
    }

    /// Takes a zero-initialized `Vec<u8>` of exact length `len`, reusing hot pooled capacity when
    /// available or allocating OS lazy zero-pages (`vec![0_u8; len]`) for large slabs.
    ///
    /// # Arguments
    ///
    /// * `len` - Exact byte length required.
    #[must_use]
    pub fn take_zeroed_bytes(&mut self, len: usize) -> Vec<u8> {
        if let Some(mut v) = self.bytes.pop() {
            if v.capacity() >= len {
                v.clear();
                v.resize(len, 0_u8);
                return v;
            }
            self.recycle_bytes(v);
        }
        vec![0_u8; len]
    }

    /// Takes a zero-initialized `Vec<f32>` of exact length `len`, reusing hot pooled capacity when
    /// available or allocating OS lazy zero-pages (`vec![0.0_f32; len]`) for large tensors.
    ///
    /// # Arguments
    ///
    /// * `len` - Exact `f32` element length required.
    #[must_use]
    pub fn take_zeroed_f32(&mut self, len: usize) -> Vec<f32> {
        if let Some(mut v) = self.f32s.pop() {
            if v.capacity() >= len {
                v.clear();
                v.resize(len, 0.0_f32);
                return v;
            }
            self.recycle_f32(v);
        }
        vec![0.0_f32; len]
    }

    /// Takes a zero-initialized `Vec<i32>` of exact length `len`, reusing hot pooled capacity when
    /// available or allocating OS lazy zero-pages (`vec![0_i32; len]`) for large tensors.
    ///
    /// # Arguments
    ///
    /// * `len` - Exact `i32` element length required.
    #[must_use]
    pub fn take_zeroed_i32(&mut self, len: usize) -> Vec<i32> {
        if let Some(mut v) = self.i32s.pop() {
            if v.capacity() >= len {
                v.clear();
                v.resize(len, 0_i32);
                return v;
            }
            self.recycle_i32(v);
        }
        vec![0_i32; len]
    }

    /// Takes a zero-initialized `Vec<u32>` of exact length `len`, reusing hot pooled capacity when
    /// available or allocating OS lazy zero-pages (`vec![0_u32; len]`) for large tensors.
    ///
    /// # Arguments
    ///
    /// * `len` - Exact `u32` element length required.
    #[must_use]
    pub fn take_zeroed_u32(&mut self, len: usize) -> Vec<u32> {
        if let Some(mut v) = self.u32s.pop() {
            if v.capacity() >= len {
                v.clear();
                v.resize(len, 0_u32);
                return v;
            }
            self.recycle_u32(v);
        }
        vec![0_u32; len]
    }

    /// Returns a `Vec<u32>` buffer to the pool if under retention limits.
    ///
    /// # Arguments
    ///
    /// * `v` - `u32` vector to recycle.
    pub fn recycle_u32(&mut self, mut v: Vec<u32>) {
        if v.capacity() > 0
            && v.capacity().saturating_mul(4) <= MAX_SCRATCH_RETAIN_BYTES
            && self.u32s.len() < MAX_SCRATCH_POOL_VECS
        {
            v.clear();
            self.u32s.push(v);
        }
    }

    /// Takes a cleared `Vec<i64>` with at least `min_cap` element capacity from the pool.
    ///
    /// # Arguments
    ///
    /// * `min_cap` - Minimum `i64` element capacity required.
    #[must_use]
    pub fn take_i64(&mut self, min_cap: usize) -> Vec<i64> {
        self.i64s.pop().map_or_else(
            || Vec::with_capacity(min_cap),
            |mut v| {
                v.clear();
                if v.capacity() < min_cap {
                    v.reserve(min_cap - v.len());
                }
                v
            },
        )
    }

    /// Returns a `Vec<i64>` buffer to the pool if under retention limits.
    ///
    /// # Arguments
    ///
    /// * `v` - `i64` vector to recycle.
    pub fn recycle_i64(&mut self, mut v: Vec<i64>) {
        if v.capacity() > 0
            && v.capacity().saturating_mul(8) <= MAX_SCRATCH_RETAIN_BYTES
            && self.i64s.len() < MAX_SCRATCH_POOL_VECS
        {
            v.clear();
            self.i64s.push(v);
        }
    }

    /// Recycles the backing vector inside a [`TypedRegisterSlot`] into the matching typed freelist.
    ///
    /// # Arguments
    ///
    /// * `slot` - Owned [`TypedRegisterSlot`] whose buffer is no longer needed.
    pub fn recycle_slot(&mut self, slot: TypedRegisterSlot) {
        match slot {
            TypedRegisterSlot::Bytes(v) => self.recycle_bytes(v),
            TypedRegisterSlot::F32(v) => self.recycle_f32(v),
            TypedRegisterSlot::F64(v) => self.recycle_f64(v),
            TypedRegisterSlot::I32(v) => self.recycle_i32(v),
            TypedRegisterSlot::U32(v) => self.recycle_u32(v),
            TypedRegisterSlot::I64(v) => self.recycle_i64(v),
        }
    }

    /// Takes the persistent `f32` L1 strip-mining scratch buffer from this pool.
    #[must_use]
    pub fn take_strip_scratch(&mut self) -> Vec<f32> {
        std::mem::take(&mut self.strip_scratch)
    }

    /// Returns the `f32` L1 strip-mining scratch buffer to this pool.
    ///
    /// # Arguments
    ///
    /// * `scratch` - Strip-mining scratch buffer to retain.
    pub fn recycle_strip_scratch(&mut self, scratch: Vec<f32>) {
        if scratch.capacity().saturating_mul(4) <= MAX_SCRATCH_RETAIN_BYTES {
            self.strip_scratch = scratch;
        }
    }
}

/// Byte threshold (`8 MiB`) above which contiguous buffer copies partition across [`super::emulator::active_gemm_worker_pool`].
pub(crate) const PARALLEL_MEMCPY_THRESHOLD_BYTES: usize = 8 * 1024 * 1024;

/// Copies `copy_len = src.len().min(dst.len())` bytes from `src` into `dst`, partitioning `>= 8 MiB`
/// transfers across [`super::emulator::active_gemm_worker_pool`] so multi-hundred-megabyte first-touch page faults
/// and DRAM transfers saturate all local socket memory channels.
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
        super::emulator::active_gemm_worker_pool().execute_parallel_items(
            n,
            1_048_576,
            |start, cnt| {
                let len = cnt.min(n.saturating_sub(start));
                // SAFETY: Each `(start, len)` chunk is disjoint and bounded within `[0..n)` of `src` and `dst`.
                let (s_sub, d_sub) = unsafe {
                    (
                        std::slice::from_raw_parts((src_base as *const u8).add(start), len),
                        std::slice::from_raw_parts_mut((dst_base as *mut u8).add(start), len),
                    )
                };
                super::emulator::simd_microkernels::stream_copy_bytes_chunk(s_sub, d_sub);
            },
        );
    } else {
        let s_sub = src.get(..n).unwrap_or(&[]);
        let d_sub = dst.get_mut(..n).unwrap_or(&mut []);
        d_sub.copy_from_slice(s_sub);
    }
}

/// Evaluates `F32` remainder matching XLA-TPU VPU reciprocal-multiply truncation
/// (`x - trunc(x * (1.0 / y)) * y`) with exact domain bounds wrapping (`|r| < |y|`) and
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
fn copy_le_bytes_to_pod<T: bytemuck::Pod>(raw: &[u8], dst: &mut [T]) {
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

    /// Reads the leading scalar lane of this [`TypedRegisterSlot`] as `i64` in `O(1)` without
    /// serializing bytes or allocating intermediate vectors (accelerating `Case`/`Switch` selectors).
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
                    let mut out = pool.take_zeroed_bytes(b.len());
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
                    let mut out = pool.take_zeroed_bytes(raw.len());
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
                    let mut out = pool.take_zeroed_bytes(raw.len());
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
                    let mut out = pool.take_zeroed_bytes(raw.len());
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
                    Self::Bytes(super::emulator::copy_slice_to_uninit_large_hbm_slab(b))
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
    #[allow(clippy::indexing_slicing)]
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
                tile.words[sublane][lane] = u32::from_le_bytes(b4);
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

/// Deferred zero-clone in-place HBM mutation descriptor for an un-elided donated
/// [`crate::compiler::TpuOpCode::SparseCoreEmbeddingUpdateFused`] bundle (`PendingInPlaceSparseCoreMutation`).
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

/// Demand-driven probed-row optimizer step plan pairing a probed
/// [`crate::compiler::TpuOpCode::SparseCoreEmbeddingUpdateFused`] bundle (`sc_b_idx`) with its
/// single-consumer `FusedElementwise` step (`step_b_idx`) and optional single-consumer 2D `Gather`s.
#[derive(Debug, Clone)]
struct ProbedSparseStepPlan {
    /// Bundle index of the consuming `SparseCoreEmbeddingUpdateFused` instruction.
    sc_b_idx: usize,
    /// Bundle index of the deferred `FusedElementwise` optimizer step instruction.
    step_b_idx: usize,
    /// `(step_operand_position, gather_bundle_index)` pairs for deferred 2D `F32` row `Gather`s.
    deferred_gathers: Vec<(usize, usize)>,
    /// Embedding row feature width `D`.
    width: usize,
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
    #[allow(clippy::indexing_slicing)]
    pub const fn wait_sync_flag(
        &self,
        device_id: u32,
        sync_flag_id: u32,
        expected_value: u32,
    ) -> LibTpuResult<()> {
        let actual_value = self.sync_flags[(sync_flag_id as usize) & 255];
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

    /// Inspects the architectural 2D `[8, 128]` (`8` sublanes $\times$ `128` lanes) `u32` register tile
    /// for vector register `vreg_index` (`VREG[0..32]`), unpacking any populated bytes from `self.vreg_tiles`
    /// or broadcasting `self.vreg_words[vreg_index & 63]` across sublane `0`.
    ///
    /// # Arguments
    ///
    /// * `vreg_index` - Architectural vector register index (`0..32`).
    #[must_use]
    #[allow(clippy::indexing_slicing)]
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
                grid[sublane][lane] = u32::from_le_bytes(b4);
            }
        } else {
            let fallback = self.vreg_words[usize::from(vreg_index) & 63];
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
    #[allow(clippy::indexing_slicing)]
    pub const fn inspect_gmr_tile(&self, gmr_index: usize) -> [f32; 4] {
        let base = (gmr_index & 3) * 4;
        [
            self.mxu_accum[base],
            self.mxu_accum[base + 1],
            self.mxu_accum[base + 2],
            self.mxu_accum[base + 3],
        ]
    }

    /// Applies an architectural 2D `[8, 128]` cross-sublane / cross-lane permutation (`perm_mode`)
    /// on vector register `src_vreg` and stores the permuted 4,096-byte tile into `dst_vreg`.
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
    #[allow(clippy::indexing_slicing)]
    pub fn apply_vreg_2d_lane_permute(&mut self, src_vreg: u8, dst_vreg: u8, perm_mode: u8) {
        let src_grid = self.inspect_vreg_2d_lanes(src_vreg);
        let mut dst_grid = [[0_u32; 128]; 8];
        match perm_mode {
            0 => dst_grid = src_grid,
            1 => {
                for s in 0..8 {
                    dst_grid[s] = src_grid[(s + 7) & 7];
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
                            dst_grid[r][base_l + c] = src_grid[c][base_l + r];
                        }
                    }
                }
            }
            _ => {
                for s in 0..8 {
                    let partner = s ^ 1;
                    for l in 0..128 {
                        let a = f32::from_bits(src_grid[s][l]);
                        let b = f32::from_bits(src_grid[partner][l]);
                        dst_grid[s][l] = (a + b).to_bits();
                    }
                }
            }
        }
        let tile2d = VregTile2D {
            words: dst_grid,
            sublane_mask: 0xFF,
        };
        let packed = tile2d.to_bytes();
        self.vreg_words[usize::from(dst_vreg) & 63] = dst_grid[0][0];
        self.vreg_2d_file.insert(dst_vreg, tile2d);
        self.vreg_tiles.insert(dst_vreg, packed);
    }

    /// Steps the `TensorCore` VLIW sequencer through a slice of [`crate::compiler::LloBundle`]s
    /// using a PC-driven fetch-decode-execute loop (`opcode == 5` unconditional jump, `opcode == 6` predicated branch
    /// on `PREG[dst_sreg]`, `opcode == 7` halt, `opcode == 8` `CALL` saving return PC in `SREG[31]`, `opcode == 9` `RET`),
    /// executing `S0`, `V0`, `M0`, `X0`, and `D0` slots in lockstep.
    ///
    /// # Arguments
    ///
    /// * `bundles` - Slice of architectural VLIW [`crate::compiler::LloBundle`]s.
    #[allow(clippy::indexing_slicing)]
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
            } else if s0.opcode == 6 && self.preg[preg_idx] {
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

    /// Decodes a generation-specific `IMEM` binary bitstream (`32B` `jfc`/`dfc`, `40B` `pfc`,
    /// `52B` `vfc`, or `64B` `gfc`/`iwc`) for `generation` and executes all decoded VLIW bundles
    /// on this [`TpuCoreVmState`].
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
    #[allow(clippy::indexing_slicing, clippy::too_many_lines)]
    pub fn step_vliw_bundle(&mut self, bundle: &crate::compiler::LloBundle) {
        let s0 = bundle.scalar_slot();
        let v0 = bundle.vector_slot();
        let m0 = bundle.matrix_slot();
        let x0 = bundle.xunary_slot();
        // S0: Scalar ALU & SMEM scratchpad update
        let s_dst = usize::from(s0.dst_sreg) & 31;
        let s_src0 = self.sreg[usize::from(s0.src0_sreg) & 31];
        let s_src1 = self.sreg[usize::from(s0.src1_sreg) & 31];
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
        self.sreg[s_dst] = s_val;
        self.smem_words[s_dst & 63] = s_val;
        self.preg[s_dst & 15] = s_val != 0;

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
        let v_src0 = self.vreg_words[usize::try_from(v0.src0_vreg).unwrap_or(0) & 63];
        let v_src1 = self.vreg_words[usize::try_from(v0.src1_vreg).unwrap_or(0) & 63];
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
        self.vreg_words[v_dst] = v_res;
        self.vmem_words[v_dst & 255] = v_res;
        self.vmask[v_dst & 7] = (v0.lane_mask & 1) != 0;
        self.step_v0_tile(v0, v_op_decoded);

        // X0: Extended Unary / Transcendental Pipeline (EUP)
        if x0.opcode != 0 {
            let x_dst = usize::from(x0.dst_vreg) & 63;
            let x_src_bits = self.vreg_words[usize::from(x0.src_vreg) & 63];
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
            self.vreg_words[x_dst] = x_res;
            let elem_type =
                ElementType::from_raw(i32::from(v0.element_type)).unwrap_or(ElementType::F32);
            self.step_x0_tile(*x0, x_op_decoded, elem_type);
        }

        // M0: Systolic Matrix Multiply Unit (MXU)
        if m0.opcode != 0 {
            let m_idx = usize::from(m0.acc_vreg) & 15;
            let k_tiles = f32::from(m0.k_tiles.max(1));
            self.mxu_accum[m_idx] += k_tiles;
            let elem_type =
                ElementType::from_raw(i32::from(v0.element_type)).unwrap_or(ElementType::F32);
            self.step_m0_tile(m0, elem_type);
        }

        // Secondary Co-Issue Slots: S1, V1, and M1 (MXU1)
        let (s1_op, v1_op, m1_acc) = bundle.dual_issue_slots();
        if s1_op != 0 {
            let sec_scalar_idx = usize::from(s0.src1_sreg) & 31;
            self.sreg[sec_scalar_idx] = self.sreg[sec_scalar_idx].wrapping_add(u64::from(s1_op));
        }
        if v1_op != 0 {
            let sec_vec_idx = usize::try_from(v0.src2_vreg).unwrap_or(0) & 63;
            self.vreg_words[sec_vec_idx] =
                self.vreg_words[sec_vec_idx].wrapping_add(u32::from(v1_op));
        }
        if m1_acc != 0 {
            let sec_mxu_idx = usize::from(m1_acc) & 15;
            self.mxu_accum[sec_mxu_idx] += 1.0;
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
            self.vreg_words[dst_slot & 63] = word0;
            self.vmem_words[dst_slot & 255] = word0;
            #[allow(clippy::cast_possible_truncation)]
            let dst_key = (dst_slot & 255) as u8;
            self.vreg_2d_file
                .insert(dst_key, VregTile2D::from_bytes(&micro_out, v0.lane_mask));
            self.vreg_tiles.insert(dst_key, micro_out.clone());
            self.vmem_allocations
                .insert((dst_slot as u64) * 256, micro_out);
        }
        let sf_idx = usize::try_from(bundle.dma_slot.sync_flag_id).unwrap_or(0) & 255;
        self.sync_flags[sf_idx] = self.sync_flags[sf_idx].wrapping_add(1);
        self.cycles_executed = self.cycles_executed.wrapping_add(1);
    }

    /// Applies the `V0` (`VectorAluSlot`) instruction across all elements of the physical tile
    /// in `vreg_tiles[src0_vreg]`, `vreg_tiles[src1_vreg]`, and `vreg_tiles[src2_vreg]` when populated,
    /// honoring `$vmr` (`vmask`) predication (`Select`, `Clamp`, `Compare*`), integer bitwise ops,
    /// and quantization (`UniformQuantize`, `UniformDequantize`, `BitcastConvert`).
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
    fn step_v0_tile(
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

    /// Applies the `X0` (`ExtendedUnarySlot`) transcendental and cross-lane `XLU` permute instruction
    /// (`Transpose`, `BroadcastInDim`, `Reverse`, `Iota`, `Roll`, `Concatenate`, `Slice`, `Pad`,
    /// `Gather`, `Scatter`) across all elements of `vreg_tiles[src_vreg]` when populated.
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
    fn step_x0_tile(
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
    fn quantize_mxu_operand(val: f64, precision_mode: u8) -> f64 {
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
    fn step_m0_tile(&mut self, mslot: &crate::compiler::MatrixMxuSlot, elem_type: ElementType) {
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

    /// Executes a binary `IMEM` stream of 64-byte [`crate::compiler::LloBundle`] words
    /// directly via a PC-driven instruction fetch loop (`self.pc`), performing real `D0` DMA transfers
    /// between `hbm` and `self.vmem_allocations`, `S0` scalar ALU and conditional PC branching,
    /// `V0` vector tile arithmetic, `X0` transcendental/permute operations, and `M0` systolic array contractions.
    ///
    /// # Arguments
    ///
    /// * `imem_bytes` - Raw `IMEM` binary image (must be a non-empty multiple of 64 bytes).
    /// * `hbm` - Mutable slice representing on-device HBM memory for `D0` DMA reads and writes.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::DeserializationFailed`] if `imem_bytes` is empty or not a 64-byte multiple.
    #[allow(clippy::indexing_slicing)]
    pub fn execute_imem_program(
        &mut self,
        imem_bytes: &[u8],
        hbm: &mut [u8],
    ) -> LibTpuResult<VmExecutionReport> {
        if imem_bytes.is_empty() || (imem_bytes.len() & 63) != 0 {
            return Err(LibTpuError::DeserializationFailed {
                reason: format!(
                    "IMEM program size ({}) must be a non-empty multiple of 64 bytes",
                    imem_bytes.len()
                ),
            });
        }
        let bundles = CompiledProgram::decode_architectural_imem(imem_bytes);
        let num_bundles = bundles.len();
        self.pc = 0;
        let mut bundles_retired = 0_u64;
        let mut dma_transfers = 0_u64;
        let mut cur_idx = 0_usize;

        while cur_idx < num_bundles {
            let bundle = &bundles[cur_idx];
            self.pc = u32::try_from(cur_idx * 64).unwrap_or(0);
            // If D0 DMA is active (dma_opcode == 1: HBM -> VMEM), stage HBM slice into VMEM
            if bundle.dma_slot.dma_opcode == 1 {
                let req_bytes = usize::try_from(bundle.dma_slot.sync_flag_id)
                    .unwrap_or(256)
                    .max(256);
                let tile_len = hbm.len().min(req_bytes);
                let vmem_key = u64::from(bundle.dma_slot.src_space) * 32;
                self.vmem_allocations
                    .insert(vmem_key, hbm[..tile_len].to_vec());
                dma_transfers += 1;
            }
            self.step_vliw_bundle(bundle);
            // If D0 DMA is VMEM -> HBM writeback (dma_opcode == 2), write result tile to HBM
            if bundle.dma_slot.dma_opcode == 2 {
                #[allow(clippy::cast_possible_truncation)]
                let dst_reg = (bundle.vector_slot().dst_vreg & 255) as u8;
                let default_tile = vec![0_u8; 16];
                let tile = self.vreg_tiles.get(&dst_reg).unwrap_or(&default_tile);
                let copy_len = hbm.len().min(tile.len());
                hbm[..copy_len].copy_from_slice(&tile[..copy_len]);
                dma_transfers += 1;
            }
            bundles_retired += 1;
            let s0 = bundle.scalar_slot();
            if s0.opcode == 5 {
                let target_idx = (s0.imm32 as usize) / 64;
                cur_idx = target_idx.min(num_bundles);
                continue;
            }
            let preg_idx = usize::from(s0.dst_sreg) & 15;
            if s0.opcode == 6 && self.preg[preg_idx] {
                let target_idx = (s0.imm32 as usize) / 64;
                cur_idx = target_idx.min(num_bundles);
                continue;
            }
            if s0.opcode == 7 {
                // Architectural Halt
                break;
            }
            if s0.opcode == 8 {
                #[allow(clippy::cast_possible_truncation)]
                {
                    self.sreg[31] = ((cur_idx + 1) * 64) as u64;
                }
                let target_idx = (s0.imm32 as usize) / 64;
                cur_idx = target_idx.min(num_bundles);
                continue;
            }
            if s0.opcode == 9 {
                let ret_idx = usize::try_from(self.sreg[31] / 64).unwrap_or(num_bundles);
                cur_idx = ret_idx.min(num_bundles);
                continue;
            }
            cur_idx += 1;
        }

        Ok(VmExecutionReport {
            final_pc: self.pc,
            bundles_retired,
            dma_transfers,
            cycles_executed: self.cycles_executed,
        })
    }

    /// Loads a raw serialized 64-byte VLIW `IMEM` binary stream, reconstructs the architectural
    /// [`crate::compiler::TpuInstructionBundle`] sequence from the decoded 512-bit instruction words,
    /// and executes the program standalone over `input_buffers` to produce `output_count` output buffers.
    ///
    /// # Arguments
    ///
    /// * `imem_bytes` - Raw `IMEM` binary image (must be a non-empty multiple of 64 bytes).
    /// * `input_buffers` - Input HBM tensor byte buffers transferred into VMEM slots `0..inputs.len()`.
    /// * `output_count` - Number of output tensor buffers requested by the caller.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::DeserializationFailed`] if `imem_bytes` is empty, not a multiple of 64 bytes,
    /// or contains an invalid VLIW opcode.
    pub fn execute_imem_binary(
        &mut self,
        imem_bytes: &[u8],
        input_buffers: Vec<Vec<u8>>,
        output_count: usize,
    ) -> LibTpuResult<Vec<Vec<u8>>> {
        if imem_bytes.is_empty() || (imem_bytes.len() & 63) != 0 {
            return Err(LibTpuError::DeserializationFailed {
                reason: format!(
                    "IMEM binary size ({}) must be a non-empty multiple of 64 bytes",
                    imem_bytes.len()
                ),
            });
        }
        let mut ir_bundles = Vec::with_capacity(imem_bytes.len() / 64);
        let mut output_slots = Vec::new();
        for (idx, chunk) in imem_bytes.chunks_exact(64).enumerate() {
            let vb = crate::compiler::decode_canonical_64b_bundle(chunk, idx * 64)?;
            let ib = TpuInstructionBundle::from_llo_bundle(&vb, u32::try_from(idx).unwrap_or(0))?;
            output_slots.push(ib.output_slot);
            ir_bundles.push(ib);
        }
        let last_out = output_slots.last().copied().unwrap_or(0);
        let first_op = ir_bundles
            .first()
            .map_or(crate::compiler::TpuOpCode::Identity, |b| b.opcode);
        let synthetic_prog = CompiledProgram {
            name: String::from("imem_binary_program"),
            format: String::from("imem"),
            program_format: crate::compiler::ProgramFormat::Mlir,
            opcode: first_op,
            instruction_bundles: ir_bundles,
            output_slots: vec![last_out; output_count.max(1)],
            parameter_shapes: Vec::new(),
            output_shapes: Vec::new(),
            parameter_shardings: Vec::new(),
            output_shardings: Vec::new(),
            explicit_parameter_shardings: Vec::new(),
            explicit_output_shardings: Vec::new(),
            global_parameter_shapes: Vec::new(),
            global_output_shapes: Vec::new(),
            parameter_memory_kinds: Vec::new(),
            output_memory_kinds: Vec::new(),
            fingerprint: String::from("imem"),
            num_replicas: 1,
            num_partitions: 1,
            cost_analysis: crate::compiler::CostAnalysis {
                flops: 1.0,
                transcendentals: 0.0,
                bytes_accessed: 256.0,
                optimal_seconds: 1.0e-6,
            },
            memory_stats: crate::compiler::CompiledMemoryStats {
                generated_code_size_in_bytes: i64::try_from(imem_bytes.len()).unwrap_or(256),
                argument_size_in_bytes: 256,
                output_size_in_bytes: 256,
                alias_size_in_bytes: 0,
                temp_size_in_bytes: 256,
            },
            hlo_module_proto: crate::proto::HloModuleProto::default(),
            buffer_assignment_proto: crate::proto::BufferAssignmentProto::default(),
            mosaic_metadata: crate::compiler::MosaicTargetMetadata::default(),
            source_bytes: Vec::new(),
            compile_options_bytes: Vec::new(),
            buffer_donations: Vec::new(),
            source_slab: None,
            sealed_resident_hash64: 0,
        };
        Ok(self.execute_compiled_program(&synthetic_prog, input_buffers, output_count))
    }

    /// Initializes `SyncFlag` counters and executes all `IMEM` overlays in a [`crate::proto::DeepseaExecutableProto`].
    ///
    /// # Arguments
    ///
    /// * `ds_exec` - Compiled [`crate::proto::DeepseaExecutableProto`] payload.
    #[allow(clippy::indexing_slicing)]
    pub fn execute_deepsea_proto(&mut self, ds_exec: &crate::proto::DeepseaExecutableProto) {
        if let Some(ref core_prog) = ds_exec.core_program {
            for seg_set in &core_prog.memory_segments {
                if !seg_set.initialized_data.is_empty() {
                    self.execute_imem_bytes(&seg_set.initialized_data);
                }
            }
        }
    }

    /// Dispatches a `TN_QUEUE_CONTINUATION` [`crate::proto::HostCommandEnvelopeProto`] event,
    /// updating the `SREG[0]` continuation sequence register, processing `IMEM` or `DMA_H2D` payloads
    /// when `opcode == 1` or `opcode == 2`, and incrementing `SYNC_FLAGS[0]`.
    ///
    /// # Arguments
    ///
    /// * `cmd` - Host command envelope from the `TensorCore` continuation queue.
    #[allow(clippy::indexing_slicing)]
    pub fn dispatch_host_command(&mut self, cmd: &crate::proto::HostCommandEnvelopeProto) {
        self.sreg[0] = cmd.continuation_id;
        if cmd.opcode == 1 {
            self.execute_imem_bytes(&cmd.payload);
        } else {
            self.vmem_allocations
                .insert(cmd.continuation_id * 256, cmd.payload.clone());
        }
        self.sync_flags[0] = self.sync_flags[0].wrapping_add(1);
    }

    /// Synthesizes a structured [`crate::proto::CoreDumpProto`] (`asic_sw.CoreDump`) snapshot
    /// from the current `TensorCore` architectural register and `PC` state.
    ///
    /// # Arguments
    ///
    /// * `reason` - Diagnostic collection reason string (e.g., `"HBM_WATCHDOG_TIMEOUT"` or `"USER_TRIGGERED"`).
    #[must_use]
    pub fn synthesize_coredump_proto(&self, reason: &str) -> crate::proto::CoreDumpProto {
        crate::proto::CoreDumpProto {
            generic_results: Some(crate::proto::CoredumpResultsProto {
                general: Some(crate::proto::CoredumpGeneralInfoProto {
                    machine_name: Some(String::from("tpu-node-0")),
                    kernel_version: Some(String::from("6.6.0-gasket")),
                    ..crate::proto::CoredumpGeneralInfoProto::default()
                }),
                anomalies: vec![crate::proto::CoredumpInfoProto {
                    category: Some(0),
                    description: Some(format!("Core 0 at PC={:#x} ({reason})", self.pc)),
                    tag: vec![String::from("ACTIVE"), String::from(reason)],
                    print: Some(true),
                }],
                ..crate::proto::CoredumpResultsProto::default()
            }),
            chip_specific: None,
        }
    }

    /// Synthesizes a structured [`crate::proto::AllCoreStateSummariesProto`] (`platforms_deepsea.jellyfish.xdb.tpu_telemetry.AllCoreStateSummaries`)
    /// capturing the active `PC` and `SyncFlag` wait state of this `TensorCore`.
    #[must_use]
    pub fn synthesize_stall_summary_proto(&self) -> crate::proto::AllCoreStateSummariesProto {
        let sync0 = self.sync_flags.first().copied().unwrap_or(0);
        let mut core_states = BTreeMap::new();
        core_states.insert(
            0,
            crate::proto::CoreStallSummaryProto {
                core_id: Some(crate::proto::TelemetryCoreIdentifierProto {
                    global_core_id: Some(0),
                    chip_id: Some(0),
                    core_on_chip: None,
                }),
                xdb_server_running: Some(false),
                error_message: Some(format!("pc={:#06x} sync0={sync0}", self.pc)),
                ..crate::proto::CoreStallSummaryProto::default()
            },
        );
        crate::proto::AllCoreStateSummariesProto {
            core_states,
            artifact_metadata: Some(crate::proto::StallArtifactMetadataProto {
                harvest_start_time_unix_micros: Some(1_762_600_000_000_000),
                harvest_end_time_unix_micros: Some(1_762_600_000_000_500),
                hostname: Some(String::from("tpu-node-0")),
                ..crate::proto::StallArtifactMetadataProto::default()
            }),
        }
    }

    /// Steps a lowered [`crate::compiler::TpuInstructionBundle`] inside this [`TpuCoreVmState`]
    /// (`DeepSeaVm`), decoding and stepping the [`crate::compiler::LloBundle`]
    /// across `S0`, `V0`, `M0`, `X0`, and `D0` functional units, stepping nested `While` /
    /// `Conditional` / `Call` sub-computation VLIW streams when present, and returning the
    /// resulting output tile bytes stored in `vreg_tiles` and `vmem_allocations`.
    ///
    /// # Arguments
    ///
    /// * `bundle` - Lowered [`crate::compiler::TpuInstructionBundle`] to step.
    /// * `default_elem_type` - Default [`ElementType`] if `bundle.attrs.output_shape` is `None`.
    /// * `operands` - Slice of input operand byte buffers from `vreg_tiles` / `vmem_allocations`.
    #[allow(clippy::indexing_slicing)]
    pub fn step_bundle_with_attrs(
        &mut self,
        bundle: &TpuInstructionBundle,
        default_elem_type: ElementType,
        operands: &[&[u8]],
    ) -> Vec<u8> {
        const ARCH_TILE_PREVIEW_BYTES: usize = 256;
        let bundle_elem_type = bundle
            .attrs
            .output_shape
            .as_ref()
            .map_or(default_elem_type, |s| s.element_type);
        let mut oversized_operand = false;
        for (&slot, &op_bytes) in bundle.operand_slots.iter().zip(operands.iter()) {
            #[allow(clippy::cast_possible_truncation)]
            let reg_key = (slot & 255) as u8;
            if op_bytes.len() > ARCH_TILE_PREVIEW_BYTES {
                oversized_operand = true;
            }
            let preview = &op_bytes[..op_bytes.len().min(ARCH_TILE_PREVIEW_BYTES)];
            self.vreg_tiles.insert(reg_key, preview.to_vec());
            self.vreg_2d_file
                .insert(reg_key, VregTile2D::from_bytes(preview, 0xFF));
        }
        if let Some(&rhs_bytes) = operands.last() {
            let preview = &rhs_bytes[..rhs_bytes.len().min(ARCH_TILE_PREVIEW_BYTES)];
            self.mxu_weights = bundle_elem_type.unpack_to_f64_vec(preview);
        }
        for sub_prog in &bundle.attrs.sub_computations {
            for sub_b in sub_prog {
                let sub_arch = sub_b.encode_architectural_bundle();
                self.pc = sub_b.pc_offset;
                self.step_vliw_bundle(&sub_arch);
            }
        }
        let mut arch_bundle = bundle.encode_architectural_bundle();
        if oversized_operand {
            for mslot in &mut arch_bundle.matrix_slots {
                mslot.flags = 0;
                mslot.k_tiles = 0;
            }
        }
        self.pc = bundle.pc_offset;
        self.imem_attr_table.remove(&bundle.pc_offset);
        self.step_vliw_bundle(&arch_bundle);
        let evaluated = SimulatedTpuHal::eval_bundle_with_attrs(bundle, bundle_elem_type, operands);
        #[allow(clippy::cast_possible_truncation)]
        let dst_key = (bundle.output_slot & 255) as u8;
        let eval_preview = &evaluated[..evaluated.len().min(ARCH_TILE_PREVIEW_BYTES)];
        self.vreg_tiles.insert(dst_key, eval_preview.to_vec());
        self.vreg_2d_file
            .insert(dst_key, VregTile2D::from_bytes(eval_preview, 0xFF));
        evaluated
    }

    /// Computes the maximum register slot referenced across `bundles` and all nested `sub_computations`.
    ///
    /// # Arguments
    ///
    /// * `bundles` - Slice of [`crate::compiler::TpuInstructionBundle`]s.
    #[must_use]
    pub fn max_slot_in_bundles(bundles: &[TpuInstructionBundle]) -> usize {
        let mut mx = 0_usize;
        for b in bundles {
            mx = mx.max(b.output_slot + b.attrs.extra_output_shapes.len());
            for &s in &b.operand_slots {
                mx = mx.max(s);
            }
            for &s in &b.attrs.while_state_slots {
                mx = mx.max(s);
            }
            if let Some(cs) = b.attrs.while_cond_slot {
                mx = mx.max(cs);
            }
            for &s in &b.attrs.while_body_slots {
                mx = mx.max(s);
            }
            for &s in &b.attrs.conditional_result_slots {
                mx = mx.max(s);
            }
            for br in &b.attrs.branch_output_slots {
                for &s in br {
                    mx = mx.max(s);
                }
            }
            for sub in &b.attrs.sub_computations {
                mx = mx.max(Self::max_slot_in_bundles(sub));
            }
        }
        mx
    }

    /// Executes a nested `While` loop bundle over the shared flat `registers` file.
    ///
    /// # Arguments
    ///
    /// * `bundle` - `While` [`TpuInstructionBundle`] carrying condition and body sub-computations.
    /// * `default_elem_type` - Fallback element type.
    /// * `registers` - Mutable flat register file shared across outer and nested scopes.
    /// * `last_result` - Mutable tracker for the most recently produced buffer.
    fn step_while_bundle(
        &mut self,
        bundle: &TpuInstructionBundle,
        default_elem_type: ElementType,
        registers: &mut [Vec<u8>],
        last_result: &mut Vec<u8>,
    ) {
        for (&st_slot, &in_slot) in bundle
            .attrs
            .while_state_slots
            .iter()
            .zip(bundle.operand_slots.iter())
        {
            let init_val = registers.get(in_slot).cloned().unwrap_or_default();
            if let Some(dst) = registers.get_mut(st_slot) {
                *dst = init_val;
            }
        }
        let cond_bundles = bundle
            .attrs
            .sub_computations
            .first()
            .map_or(&[][..], Vec::as_slice);
        let body_bundles = bundle
            .attrs
            .sub_computations
            .get(1)
            .map_or(&[][..], Vec::as_slice);
        for _ in 0..1024_usize {
            self.step_bundles_on_registers(cond_bundles, default_elem_type, registers, last_result);
            let keep_going = bundle
                .attrs
                .while_cond_slot
                .and_then(|cs| registers.get(cs))
                .is_some_and(|bytes| bytes.iter().any(|&b| b != 0));
            if !keep_going {
                break;
            }
            self.step_bundles_on_registers(body_bundles, default_elem_type, registers, last_result);
            let next_vals: Vec<Vec<u8>> = bundle
                .attrs
                .while_body_slots
                .iter()
                .map(|&bs| registers.get(bs).cloned().unwrap_or_default())
                .collect();
            for (&st_slot, next_val) in bundle.attrs.while_state_slots.iter().zip(next_vals) {
                last_result.clone_from(&next_val);
                if let Some(dst) = registers.get_mut(st_slot) {
                    *dst = next_val;
                }
            }
        }
    }

    /// Executes a nested `Conditional` branch bundle over the shared flat `registers` file.
    ///
    /// # Arguments
    ///
    /// * `bundle` - `Conditional` [`TpuInstructionBundle`] carrying branch sub-computations.
    /// * `default_elem_type` - Fallback element type.
    /// * `registers` - Mutable flat register file shared across outer and nested scopes.
    /// * `last_result` - Mutable tracker for the most recently produced buffer.
    fn step_conditional_bundle(
        &mut self,
        bundle: &TpuInstructionBundle,
        default_elem_type: ElementType,
        registers: &mut [Vec<u8>],
        last_result: &mut Vec<u8>,
    ) {
        let sel_bytes = bundle
            .operand_slots
            .first()
            .and_then(|&s| registers.get(s))
            .map_or(&[][..], Vec::as_slice);
        let num_br = bundle.attrs.sub_computations.len();
        let branch_idx = if bundle.attrs.conditional_is_indexed {
            let sel_ty = bundle
                .attrs
                .input_shapes
                .first()
                .map_or(ElementType::S32, |s| s.element_type);
            let raw_i = sel_ty
                .unpack_to_i128_vec(sel_bytes)
                .first()
                .copied()
                .unwrap_or(0);
            if raw_i < 0 {
                num_br.saturating_sub(1)
            } else {
                let max_br = num_br.saturating_sub(1);
                usize::try_from(raw_i).unwrap_or(max_br).min(max_br)
            }
        } else if sel_bytes.iter().any(|&b| b != 0) {
            0
        } else {
            1.min(num_br.saturating_sub(1))
        };
        let chosen = bundle
            .attrs
            .sub_computations
            .get(branch_idx)
            .map_or(&[][..], Vec::as_slice);
        self.step_bundles_on_registers(chosen, default_elem_type, registers, last_result);
        if let Some(br_outs) = bundle.attrs.branch_output_slots.get(branch_idx) {
            let vals: Vec<Vec<u8>> = br_outs
                .iter()
                .map(|&s| registers.get(s).cloned().unwrap_or_default())
                .collect();
            for (&dst_s, val) in bundle.attrs.conditional_result_slots.iter().zip(vals) {
                last_result.clone_from(&val);
                if let Some(dst) = registers.get_mut(dst_s) {
                    *dst = val;
                }
            }
        }
    }

    /// Evaluates a slice of [`TpuInstructionBundle`]s over a shared flat `registers` slice,
    /// supporting nested `While` and `Conditional` sub-computations cleanly.
    ///
    /// # Arguments
    ///
    /// * `bundles` - Slice of instruction bundles to execute sequentially.
    /// * `default_elem_type` - Fallback element type.
    /// * `registers` - Mutable flat register file shared across outer and nested scopes.
    /// * `last_result` - Mutable tracker for the most recently produced buffer.
    pub fn step_bundles_on_registers(
        &mut self,
        bundles: &[TpuInstructionBundle],
        default_elem_type: ElementType,
        registers: &mut [Vec<u8>],
        last_result: &mut Vec<u8>,
    ) {
        for bundle in bundles {
            if bundle.opcode == crate::compiler::TpuOpCode::While
                && !bundle.attrs.while_state_slots.is_empty()
                && bundle.attrs.sub_computations.len() >= 2
            {
                self.step_while_bundle(bundle, default_elem_type, registers, last_result);
                continue;
            }
            if bundle.opcode == crate::compiler::TpuOpCode::Conditional
                && !bundle.attrs.conditional_result_slots.is_empty()
                && !bundle.attrs.sub_computations.is_empty()
            {
                self.step_conditional_bundle(bundle, default_elem_type, registers, last_result);
                continue;
            }
            let mut op_slices: Vec<&[u8]> = Vec::with_capacity(bundle.operand_slots.len());
            for &slot in &bundle.operand_slots {
                let slice = registers.get(slot).map_or(&[][..], Vec::as_slice);
                op_slices.push(slice);
            }
            if !bundle.attrs.extra_output_shapes.is_empty() {
                let multi_outs = SimulatedTpuHal::eval_multi_output_bundle_with_attrs(
                    bundle,
                    default_elem_type,
                    &op_slices,
                );
                for (offset, val) in multi_outs.into_iter().enumerate() {
                    last_result.clone_from(&val);
                    if let Some(dst) = registers.get_mut(bundle.output_slot + offset) {
                        *dst = val;
                    }
                }
                continue;
            }
            let evaluated = self.step_bundle_with_attrs(bundle, default_elem_type, &op_slices);
            if let Some(dst) = registers.get_mut(bundle.output_slot) {
                *dst = evaluated;
            } else {
                *last_result = evaluated;
            }
        }
    }

    /// Evaluates a slice of [`TpuInstructionBundle`]s over `registers` using pooled native
    /// [`TypedRegisterSlot`] lane buffers (`F32`, `I32`, `U32`, `F64`, `I64`, `Bytes`) to eliminate
    /// intermediate `u8 <-> f64` conversions across multi-device SPMD spans.
    ///
    /// # Arguments
    ///
    /// * `bundles` - Slice of instruction bundles to execute sequentially.
    /// * `default_elem_type` - Fallback element type.
    /// * `registers` - Mutable flat register file shared across SPMD barrier spans.
    /// * `last_result` - Mutable tracker for the most recently produced buffer.
    pub fn step_bundles_on_registers_typed(
        &mut self,
        bundles: &[TpuInstructionBundle],
        default_elem_type: ElementType,
        registers: &mut [Vec<u8>],
        last_result: &mut Vec<u8>,
    ) {
        ExecutionScratchPool::with_thread_local(|pool| {
            let mut typed_regs: Vec<TypedRegisterSlot> = registers
                .iter_mut()
                .map(|r| TypedRegisterSlot::Bytes(std::mem::take(r)))
                .collect();
            self.step_typed_bundle_list(
                bundles,
                default_elem_type,
                &mut typed_regs,
                pool,
                last_result,
            );
            for (dst, slot) in registers.iter_mut().zip(typed_regs) {
                *dst = slot.into_le_bytes_vec(pool);
            }
        });
    }

    /// Evaluates a contiguous span of [`TpuInstructionBundle`]s directly on an already-live
    /// [`TypedRegisterSlot`] register slice using the thread-local [`ExecutionScratchPool`],
    /// keeping `F32` / integer register vectors resident across multi-collective SPMD barriers.
    ///
    /// # Arguments
    ///
    /// * `bundles` - Contiguous instruction bundle span to evaluate.
    /// * `base_b_idx` - Global bundle start index of `bundles` within the parent schedule.
    /// * `default_elem_type` - Fallback [`ElementType`].
    /// * `typed_regs` - Mutable [`TypedRegisterSlot`] register slice kept live across spans.
    /// * `last_result` - Mutable fallback output byte buffer.
    /// * `slot_last_uses` - Optional per-slot global final-consumer bundle index table.
    pub fn step_bundles_on_typed_registers_span(
        &mut self,
        bundles: &[TpuInstructionBundle],
        base_b_idx: usize,
        default_elem_type: ElementType,
        typed_regs: &mut [TypedRegisterSlot],
        last_result: &mut Vec<u8>,
        slot_last_uses: Option<&[usize]>,
    ) {
        ExecutionScratchPool::with_thread_local(|pool| {
            self.step_typed_bundle_list_with_liveness(
                bundles,
                default_elem_type,
                typed_regs,
                pool,
                last_result,
                slot_last_uses.map(|lu| (base_b_idx, lu)),
            );
        });
    }

    /// Writes `new_slot` into `typed_regs[dst_slot]`, recycling any previous slot buffer into `pool`.
    ///
    /// # Arguments
    ///
    /// * `typed_regs` - Mutable slice of active [`TypedRegisterSlot`] registers.
    /// * `dst_slot` - Target register slot index.
    /// * `new_slot` - Newly computed [`TypedRegisterSlot`] value.
    /// * `pool` - [`ExecutionScratchPool`] receiving overwritten buffers.
    fn store_typed_slot(
        typed_regs: &mut [TypedRegisterSlot],
        dst_slot: usize,
        new_slot: TypedRegisterSlot,
        pool: &mut ExecutionScratchPool,
    ) {
        if let Some(dst) = typed_regs.get_mut(dst_slot) {
            let old = std::mem::replace(dst, new_slot);
            pool.recycle_slot(old);
        } else {
            pool.recycle_slot(new_slot);
        }
    }

    /// Reads a 32-bit little-endian word at `word_idx` from any [`TypedRegisterSlot`] variant
    /// without mutating or allocating.
    ///
    /// # Arguments
    ///
    /// * `slot` - Source [`TypedRegisterSlot`].
    /// * `word_idx` - 32-bit word offset within `slot`.
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    fn read_typed_reg_u32_word(slot: &TypedRegisterSlot, word_idx: usize) -> u32 {
        match slot {
            TypedRegisterSlot::U32(v) => v.get(word_idx).copied().unwrap_or(0),
            TypedRegisterSlot::I32(v) => v.get(word_idx).copied().unwrap_or(0) as u32,
            TypedRegisterSlot::F32(v) => v.get(word_idx).copied().unwrap_or(0.0).to_bits(),
            TypedRegisterSlot::I64(v) => {
                let raw = v.get(word_idx / 2).copied().unwrap_or(0) as u64;
                if (word_idx & 1) == 1 {
                    (raw >> 32) as u32
                } else {
                    raw as u32
                }
            }
            TypedRegisterSlot::F64(v) => {
                let raw = v.get(word_idx / 2).copied().unwrap_or(0.0).to_bits();
                if (word_idx & 1) == 1 {
                    (raw >> 32) as u32
                } else {
                    raw as u32
                }
            }
            TypedRegisterSlot::Bytes(b) => {
                let start = word_idx * 4;
                b.get(start..start + 4)
                    .and_then(|s| <[u8; 4]>::try_from(s).ok())
                    .map_or(0, u32::from_le_bytes)
            }
        }
    }

    /// Returns `true` if `slot` holds an 8-byte scalar (e.g. `S64` / `U64` seed).
    ///
    /// # Arguments
    ///
    /// * `slot` - Source [`TypedRegisterSlot`].
    fn typed_reg_is_64bit_seed(slot: &TypedRegisterSlot) -> bool {
        match slot {
            TypedRegisterSlot::I64(v) => !v.is_empty(),
            TypedRegisterSlot::F64(v) => !v.is_empty(),
            TypedRegisterSlot::Bytes(b) => b.len() >= 8,
            TypedRegisterSlot::U32(v) => v.len() >= 2,
            TypedRegisterSlot::I32(v) => v.len() >= 2,
            TypedRegisterSlot::F32(v) => v.len() >= 2,
        }
    }

    /// Decodes a `[u32; 2]` Threefry/Philox key directly from [`TypedRegisterSlot`] operands.
    ///
    /// # Arguments
    ///
    /// * `key_mode` - [`crate::compiler::PrngKeyInputMode`] specifying key operand layout.
    /// * `operand_slots` - Bundle operand slot indices.
    /// * `typed_regs` - Active [`TypedRegisterSlot`] register slice.
    fn decode_prng_key_typed(
        key_mode: crate::compiler::PrngKeyInputMode,
        operand_slots: &[usize],
        typed_regs: &[TypedRegisterSlot],
    ) -> [u32; 2] {
        let s0 = operand_slots.first().and_then(|&i| typed_regs.get(i));
        match key_mode {
            crate::compiler::PrngKeyInputMode::ScalarSeed => s0.map_or([0, 0], |reg0| {
                if Self::typed_reg_is_64bit_seed(reg0) {
                    [
                        Self::read_typed_reg_u32_word(reg0, 1),
                        Self::read_typed_reg_u32_word(reg0, 0),
                    ]
                } else {
                    [0_u32, Self::read_typed_reg_u32_word(reg0, 0)]
                }
            }),
            crate::compiler::PrngKeyInputMode::PackedKey2xU32 => s0.map_or([0, 0], |reg0| {
                [
                    Self::read_typed_reg_u32_word(reg0, 0),
                    Self::read_typed_reg_u32_word(reg0, 1),
                ]
            }),
            crate::compiler::PrngKeyInputMode::SplitKeyWords => {
                let w0 = s0.map_or(0, |r| Self::read_typed_reg_u32_word(r, 0));
                let w1 = operand_slots
                    .get(1)
                    .and_then(|&i| typed_regs.get(i))
                    .map_or(0, |r| Self::read_typed_reg_u32_word(r, 0));
                [w0, w1]
            }
        }
    }

    /// Evaluates a [`crate::compiler::TpuOpCode::Threefry2x32Fused`] bundle directly into pooled
    /// [`TypedRegisterSlot`] buffers without intermediate byte-buffer allocations.
    ///
    /// # Arguments
    ///
    /// * `bundle` - Fused PRNG [`TpuInstructionBundle`].
    /// * `typed_regs` - Active [`TypedRegisterSlot`] register file.
    /// * `pool` - Thread-local [`ExecutionScratchPool`].
    #[allow(
        clippy::too_many_lines,
        clippy::cast_precision_loss,
        clippy::cast_possible_wrap,
        clippy::cast_possible_truncation
    )]
    fn try_step_threefry_fused_typed(
        &mut self,
        bundle: &TpuInstructionBundle,
        typed_regs: &mut [TypedRegisterSlot],
        pool: &mut ExecutionScratchPool,
    ) -> bool {
        use crate::compiler::{PrngKeyInputMode, RngDistributionFusionAttr};
        let fallback_elems = bundle
            .attrs
            .output_shape
            .as_ref()
            .map_or(4, |s| s.element_count().max(1));
        let default_attr = RngDistributionFusionAttr::RawBits {
            key_mode: if bundle.operand_slots.len() >= 2 {
                PrngKeyInputMode::SplitKeyWords
            } else {
                PrngKeyInputMode::ScalarSeed
            },
            half_lanes: fallback_elems.div_ceil(2),
            output_elems: fallback_elems,
            iota_counters: true,
        };
        let attr = bundle.attrs.prng_fusion.as_ref().unwrap_or(&default_attr);
        let part_xor = bundle.attrs.prng_stream_mode.is_partitionable_xor();
        let result_slot = match attr {
            RngDistributionFusionAttr::RawBits {
                key_mode,
                half_lanes,
                output_elems,
                iota_counters: true,
            } => {
                let key = Self::decode_prng_key_typed(*key_mode, &bundle.operand_slots, typed_regs);
                let cap = (*output_elems).max(half_lanes.saturating_mul(2));
                let mut words = pool.take_u32(cap);
                words.resize(cap, 0_u32);
                SimulatedTpuHal::eval_threefry2x32_stream_u32(
                    key,
                    *half_lanes,
                    *output_elems,
                    part_xor,
                    &mut words,
                );
                words.truncate(*output_elems);
                TypedRegisterSlot::U32(words)
            }
            RngDistributionFusionAttr::KeySplit {
                key_mode,
                num_keys,
                convert_to_f32,
            } => {
                let key = Self::decode_prng_key_typed(*key_mode, &bundle.operand_slots, typed_regs);
                let total = num_keys.saturating_mul(2);
                let mut words = pool.take_u32(total);
                words.resize(total, 0_u32);
                SimulatedTpuHal::eval_threefry2x32_key_split_u32(
                    key, *num_keys, part_xor, &mut words,
                );
                if *convert_to_f32 {
                    let mut floats = pool.take_f32(total);
                    floats.extend(words.iter().map(|&w| w as f32));
                    pool.recycle_u32(words);
                    TypedRegisterSlot::F32(floats)
                } else {
                    TypedRegisterSlot::U32(words)
                }
            }
            RngDistributionFusionAttr::UniformF32 {
                key_mode,
                half_lanes,
                output_elems,
                iota_counters: true,
                mantissa_shift,
                const_minval_bits,
                const_maxval_bits,
            } => {
                let key = Self::decode_prng_key_typed(*key_mode, &bundle.operand_slots, typed_regs);
                let idx = key_mode.key_operand_count();
                let minval = const_minval_bits.map_or_else(
                    || {
                        bundle
                            .operand_slots
                            .get(idx)
                            .and_then(|&s| typed_regs.get(s))
                            .map_or(0.0_f32, |r| {
                                f32::from_bits(Self::read_typed_reg_u32_word(r, 0))
                            })
                    },
                    f32::from_bits,
                );
                let maxval = const_maxval_bits.map_or_else(
                    || {
                        bundle
                            .operand_slots
                            .get(idx + 1)
                            .and_then(|&s| typed_regs.get(s))
                            .map_or(1.0_f32, |r| {
                                f32::from_bits(Self::read_typed_reg_u32_word(r, 0))
                            })
                    },
                    f32::from_bits,
                );
                let mut out = pool.take_f32(*output_elems);
                out.resize(*output_elems, 0.0_f32);
                SimulatedTpuHal::eval_threefry2x32_uniform_f32_mode(
                    key,
                    *half_lanes,
                    *output_elems,
                    *mantissa_shift,
                    minval,
                    maxval,
                    part_xor,
                    &mut out,
                );
                TypedRegisterSlot::F32(out)
            }
            RngDistributionFusionAttr::NormalF32 {
                key_mode,
                half_lanes,
                output_elems,
                iota_counters: true,
            } => {
                let key = Self::decode_prng_key_typed(*key_mode, &bundle.operand_slots, typed_regs);
                let mut out = pool.take_f32(*output_elems);
                out.resize(*output_elems, 0.0_f32);
                SimulatedTpuHal::eval_threefry2x32_normal_f32_mode(
                    key,
                    *half_lanes,
                    *output_elems,
                    part_xor,
                    &mut out,
                );
                TypedRegisterSlot::F32(out)
            }
            RngDistributionFusionAttr::RandIntI32 {
                key_mode,
                half_lanes,
                output_elems,
                const_minval,
                const_maxval,
            } => {
                let key = Self::decode_prng_key_typed(*key_mode, &bundle.operand_slots, typed_regs);
                let idx = key_mode.key_operand_count();
                let minval = const_minval.unwrap_or_else(|| {
                    bundle
                        .operand_slots
                        .get(idx)
                        .and_then(|&s| typed_regs.get(s))
                        .map_or(0_i32, |r| Self::read_typed_reg_u32_word(r, 0) as i32)
                });
                let maxval = const_maxval.unwrap_or_else(|| {
                    bundle
                        .operand_slots
                        .get(idx + 1)
                        .and_then(|&s| typed_regs.get(s))
                        .map_or(1_i32, |r| Self::read_typed_reg_u32_word(r, 0) as i32)
                });
                let mut out = pool.take_i32(*output_elems);
                out.resize(*output_elems, 0_i32);
                SimulatedTpuHal::eval_threefry2x32_randint_i32_mode(
                    key,
                    *half_lanes,
                    *output_elems,
                    minval,
                    maxval,
                    part_xor,
                    &mut out,
                );
                TypedRegisterSlot::I32(out)
            }
            RngDistributionFusionAttr::Philox4x32 {
                key_mode,
                output_elems,
            } => {
                let key = Self::decode_prng_key_typed(*key_mode, &bundle.operand_slots, typed_regs);
                let blocks = output_elems.div_ceil(4);
                let mut words = pool.take_u32(blocks.saturating_mul(4));
                for blk in 0..blocks {
                    let quad = SimulatedTpuHal::philox4x32_10(key, [blk as u32, 0, 0, 0]);
                    words.extend_from_slice(&quad);
                }
                words.truncate(*output_elems);
                TypedRegisterSlot::U32(words)
            }
            _ => return false,
        };
        self.pc = bundle.pc_offset;
        self.cycles_executed = self.cycles_executed.saturating_add(1);
        Self::store_typed_slot(typed_regs, bundle.output_slot, result_slot, pool);
        true
    }

    /// Evaluates 1D `Iota`, 32-bit `BitcastConvert`, `Convert`, scalar `BroadcastInDim`, 1D `Slice`,
    /// and rank-1 `Concatenate` directly over [`TypedRegisterSlot`] lanes.
    ///
    /// # Arguments
    ///
    /// * `bundle` - Lowered [`TpuInstructionBundle`] to evaluate.
    /// * `in_et` - Resolved primary input [`ElementType`].
    /// * `out_et` - Resolved output [`ElementType`].
    /// * `typed_regs` - Active [`TypedRegisterSlot`] register slice.
    /// * `pool` - Thread-local [`ExecutionScratchPool`].
    #[allow(
        clippy::too_many_lines,
        clippy::indexing_slicing,
        clippy::cast_possible_truncation,
        clippy::cast_possible_wrap,
        clippy::cast_sign_loss,
        clippy::cast_precision_loss
    )]
    fn try_step_typed_convert_or_shape(
        &mut self,
        bundle: &TpuInstructionBundle,
        in_et: ElementType,
        out_et: ElementType,
        typed_regs: &mut [TypedRegisterSlot],
        pool: &mut ExecutionScratchPool,
    ) -> bool {
        use crate::compiler::TpuOpCode;
        if bundle.opcode == TpuOpCode::Iota
            && let Some(out_sh) = &bundle.attrs.output_shape
            && out_sh.dims.len() == 1
        {
            let n = out_sh.element_count();
            let slot = match out_et {
                ElementType::U32 => {
                    let v = if n >= 262_144 {
                        let mut v = pool.take_zeroed_u32(n);
                        let base_addr = v.as_mut_ptr() as usize;
                        let total = v.len();
                        super::global_gemm_worker_pool().execute_parallel_items(
                            n,
                            65_536,
                            |start, cnt| {
                                // SAFETY: Disjoint `[start .. start + len)` slice of `v`.
                                let sub = unsafe {
                                    let ptr = (base_addr as *mut u32).add(start);
                                    let len = cnt.min(total.saturating_sub(start));
                                    std::slice::from_raw_parts_mut(ptr, len)
                                };
                                for (off, slot_mut) in sub.iter_mut().enumerate() {
                                    *slot_mut = (start + off) as u32;
                                }
                            },
                        );
                        v
                    } else {
                        let mut v = pool.take_u32(n);
                        v.extend((0..n).map(|i| i as u32));
                        v
                    };
                    TypedRegisterSlot::U32(v)
                }
                ElementType::S32 => {
                    let v = if n >= 262_144 {
                        let mut v = pool.take_zeroed_i32(n);
                        let base_addr = v.as_mut_ptr() as usize;
                        let total = v.len();
                        super::global_gemm_worker_pool().execute_parallel_items(
                            n,
                            65_536,
                            |start, cnt| {
                                // SAFETY: Disjoint `[start .. start + len)` slice of `v`.
                                let sub = unsafe {
                                    let ptr = (base_addr as *mut i32).add(start);
                                    let len = cnt.min(total.saturating_sub(start));
                                    std::slice::from_raw_parts_mut(ptr, len)
                                };
                                for (off, slot_mut) in sub.iter_mut().enumerate() {
                                    *slot_mut = (start + off) as i32;
                                }
                            },
                        );
                        v
                    } else {
                        let mut v = pool.take_i32(n);
                        v.extend((0..n).map(|i| i as i32));
                        v
                    };
                    TypedRegisterSlot::I32(v)
                }
                ElementType::F32 => {
                    let v = if n >= 262_144 {
                        let mut v = pool.take_zeroed_f32(n);
                        let base_addr = v.as_mut_ptr() as usize;
                        let total = v.len();
                        super::global_gemm_worker_pool().execute_parallel_items(
                            n,
                            65_536,
                            |start, cnt| {
                                // SAFETY: Disjoint `[start .. start + cnt)` slice of `v`.
                                let sub = unsafe {
                                    let ptr = (base_addr as *mut f32).add(start);
                                    let len = cnt.min(total.saturating_sub(start));
                                    std::slice::from_raw_parts_mut(ptr, len)
                                };
                                for (off, slot_mut) in sub.iter_mut().enumerate() {
                                    *slot_mut = (start + off) as f32;
                                }
                            },
                        );
                        v
                    } else {
                        let mut v = pool.take_f32(n);
                        v.extend((0..n).map(|i| i as f32));
                        v
                    };
                    TypedRegisterSlot::F32(v)
                }
                _ => return false,
            };
            self.pc = bundle.pc_offset;
            self.cycles_executed = self.cycles_executed.saturating_add(1);
            Self::store_typed_slot(typed_regs, bundle.output_slot, slot, pool);
            return true;
        }

        if bundle.opcode == TpuOpCode::Concatenate
            && bundle.attrs.concat_dim == 0
            && !bundle.operand_slots.is_empty()
            && bundle
                .attrs
                .output_shape
                .as_ref()
                .is_some_and(|s| s.dims.len() == 1)
            && bundle.operand_slots.iter().all(|&s| s < typed_regs.len())
        {
            match out_et {
                ElementType::U32 => {
                    for &s in &bundle.operand_slots {
                        if !typed_regs[s].promote_to_u32_in_place(pool) {
                            return false;
                        }
                    }
                    let mut out = pool.take_u32(
                        bundle
                            .attrs
                            .output_shape
                            .as_ref()
                            .map_or(0, crate::types::Shape::element_count),
                    );
                    for &s in &bundle.operand_slots {
                        out.extend_from_slice(typed_regs[s].as_u32_slice());
                    }
                    self.pc = bundle.pc_offset;
                    self.cycles_executed = self.cycles_executed.saturating_add(1);
                    Self::store_typed_slot(
                        typed_regs,
                        bundle.output_slot,
                        TypedRegisterSlot::U32(out),
                        pool,
                    );
                    return true;
                }
                ElementType::S32 => {
                    for &s in &bundle.operand_slots {
                        if !typed_regs[s].promote_to_i32_in_place(pool) {
                            return false;
                        }
                    }
                    let mut out = pool.take_i32(
                        bundle
                            .attrs
                            .output_shape
                            .as_ref()
                            .map_or(0, crate::types::Shape::element_count),
                    );
                    for &s in &bundle.operand_slots {
                        out.extend_from_slice(typed_regs[s].as_i32_slice());
                    }
                    self.pc = bundle.pc_offset;
                    self.cycles_executed = self.cycles_executed.saturating_add(1);
                    Self::store_typed_slot(
                        typed_regs,
                        bundle.output_slot,
                        TypedRegisterSlot::I32(out),
                        pool,
                    );
                    return true;
                }
                ElementType::F32 => {
                    for &s in &bundle.operand_slots {
                        if !typed_regs[s].promote_to_f32_in_place(pool) {
                            return false;
                        }
                    }
                    let mut out = pool.take_f32(
                        bundle
                            .attrs
                            .output_shape
                            .as_ref()
                            .map_or(0, crate::types::Shape::element_count),
                    );
                    for &s in &bundle.operand_slots {
                        out.extend_from_slice(typed_regs[s].as_f32_slice());
                    }
                    self.pc = bundle.pc_offset;
                    self.cycles_executed = self.cycles_executed.saturating_add(1);
                    Self::store_typed_slot(
                        typed_regs,
                        bundle.output_slot,
                        TypedRegisterSlot::F32(out),
                        pool,
                    );
                    return true;
                }
                _ => return false,
            }
        }

        if bundle.opcode == TpuOpCode::Concatenate
            && out_et == ElementType::F32
            && !bundle.operand_slots.is_empty()
            && let Some(out_sh) = &bundle.attrs.output_shape
            && out_sh.dims.len() == 2
            && bundle.attrs.input_shapes.len() == bundle.operand_slots.len()
            && bundle.operand_slots.iter().all(|&s| s < typed_regs.len())
        {
            for &s in &bundle.operand_slots {
                if !typed_regs[s].promote_to_f32_in_place(pool) {
                    return false;
                }
            }
            let total_elems = out_sh.element_count();
            let mut out = pool.take_f32(total_elems);
            if bundle.attrs.concat_dim == 0 {
                for &s in &bundle.operand_slots {
                    out.extend_from_slice(typed_regs[s].as_f32_slice());
                }
            } else if bundle.attrs.concat_dim == 1 {
                let rows = usize::try_from(out_sh.dims.first().copied().unwrap_or(0)).unwrap_or(0);
                for r in 0..rows {
                    for (op_i, &s) in bundle.operand_slots.iter().enumerate() {
                        let cols_i = bundle
                            .attrs
                            .input_shapes
                            .get(op_i)
                            .and_then(|sh| sh.dims.get(1).copied())
                            .and_then(|d| usize::try_from(d).ok())
                            .unwrap_or(0);
                        if let Some(row_sl) = typed_regs[s]
                            .as_f32_slice()
                            .get(r * cols_i..(r + 1) * cols_i)
                        {
                            out.extend_from_slice(row_sl);
                        }
                    }
                }
            } else {
                pool.recycle_f32(out);
                return false;
            }
            if out.len() != total_elems {
                pool.recycle_f32(out);
                return false;
            }
            self.pc = bundle.pc_offset;
            self.cycles_executed = self.cycles_executed.saturating_add(1);
            Self::store_typed_slot(
                typed_regs,
                bundle.output_slot,
                TypedRegisterSlot::F32(out),
                pool,
            );
            return true;
        }

        if bundle.opcode == TpuOpCode::Pad
            && in_et == ElementType::F32
            && out_et == ElementType::F32
            && bundle.operand_slots.len() == 2
            && let (Some(in_sh), Some(out_sh)) = (
                bundle.attrs.input_shapes.first(),
                bundle.attrs.output_shape.as_ref(),
            )
            && in_sh.dims.len() == 2
            && out_sh.dims.len() == 2
            && bundle.attrs.pad_interior.iter().all(|&p| p == 0)
        {
            let s_in = bundle.operand_slots[0];
            let s_pv = bundle.operand_slots[1];
            if s_in < typed_regs.len()
                && s_pv < typed_regs.len()
                && typed_regs[s_in].promote_to_f32_in_place(pool)
                && typed_regs[s_pv].promote_to_f32_in_place(pool)
            {
                let src = typed_regs[s_in].as_f32_slice();
                let pv = typed_regs[s_pv].as_f32_slice();
                let in_r = usize::try_from(in_sh.dims[0]).unwrap_or(0);
                let in_c = usize::try_from(in_sh.dims[1]).unwrap_or(0);
                let out_r = usize::try_from(out_sh.dims[0]).unwrap_or(0);
                let out_c = usize::try_from(out_sh.dims[1]).unwrap_or(0);
                let low_r = bundle.attrs.pad_edge_low.first().copied().unwrap_or(0);
                let low_c = bundle.attrs.pad_edge_low.get(1).copied().unwrap_or(0);
                let fill = pv.first().copied().unwrap_or(0.0_f32);
                let mut out = pool.take_f32(out_r * out_c);
                out.resize(out_r * out_c, fill);
                for r in 0..in_r {
                    let dr = r + low_r;
                    if dr < out_r
                        && let (Some(src_row), Some(dst_row)) = (
                            src.get(r * in_c..(r + 1) * in_c),
                            out.get_mut(dr * out_c + low_c..dr * out_c + low_c + in_c),
                        )
                    {
                        dst_row.copy_from_slice(src_row);
                    }
                }
                self.pc = bundle.pc_offset;
                self.cycles_executed = self.cycles_executed.saturating_add(1);
                Self::store_typed_slot(
                    typed_regs,
                    bundle.output_slot,
                    TypedRegisterSlot::F32(out),
                    pool,
                );
                return true;
            }
        }

        if bundle.operand_slots.len() != 1 {
            return false;
        }
        let s0 = bundle.operand_slots[0];
        if s0 >= typed_regs.len() {
            return false;
        }

        if bundle.opcode == TpuOpCode::BitcastConvert
            && matches!(
                in_et,
                ElementType::F32 | ElementType::U32 | ElementType::S32
            )
            && matches!(
                out_et,
                ElementType::F32 | ElementType::U32 | ElementType::S32
            )
        {
            let mut cloned = typed_regs[s0].clone_pooled(pool);
            let ok = match out_et {
                ElementType::F32 => cloned.promote_to_f32_in_place(pool),
                ElementType::U32 => cloned.promote_to_u32_in_place(pool),
                _ => cloned.promote_to_i32_in_place(pool),
            };
            if !ok {
                pool.recycle_slot(cloned);
                return false;
            }
            self.pc = bundle.pc_offset;
            self.cycles_executed = self.cycles_executed.saturating_add(1);
            Self::store_typed_slot(typed_regs, bundle.output_slot, cloned, pool);
            return true;
        }

        if bundle.opcode == TpuOpCode::Convert {
            let converted = match (in_et, out_et) {
                (ElementType::U32, ElementType::F32)
                    if typed_regs[s0].promote_to_u32_in_place(pool) =>
                {
                    let src = typed_regs[s0].as_u32_slice();
                    let out = if src.len() >= 262_144 {
                        let mut out = pool.take_zeroed_f32(src.len());
                        let dst_base = out.as_mut_ptr() as usize;
                        let total = out.len();
                        super::global_gemm_worker_pool().execute_parallel_items(
                            src.len(),
                            65_536,
                            |start, cnt| {
                                let len = cnt.min(total.saturating_sub(start));
                                // SAFETY: Disjoint `[start .. start + len)` slice of `out`.
                                let dst_sub = unsafe {
                                    std::slice::from_raw_parts_mut(
                                        (dst_base as *mut f32).add(start),
                                        len,
                                    )
                                };
                                let s_sub = src.get(start..start + len).unwrap_or(&[]);
                                for (d, &x) in dst_sub.iter_mut().zip(s_sub) {
                                    *d = x as f32;
                                }
                            },
                        );
                        out
                    } else {
                        let mut out = pool.take_f32(src.len());
                        out.extend(src.iter().map(|&x| x as f32));
                        out
                    };
                    TypedRegisterSlot::F32(out)
                }
                (ElementType::S32, ElementType::F32)
                    if typed_regs[s0].promote_to_i32_in_place(pool) =>
                {
                    let src = typed_regs[s0].as_i32_slice();
                    let out = if src.len() >= 262_144 {
                        let mut out = pool.take_zeroed_f32(src.len());
                        let dst_base = out.as_mut_ptr() as usize;
                        let total = out.len();
                        super::global_gemm_worker_pool().execute_parallel_items(
                            src.len(),
                            65_536,
                            |start, cnt| {
                                let len = cnt.min(total.saturating_sub(start));
                                // SAFETY: Disjoint `[start .. start + len)` slice of `out`.
                                let dst_sub = unsafe {
                                    std::slice::from_raw_parts_mut(
                                        (dst_base as *mut f32).add(start),
                                        len,
                                    )
                                };
                                let s_sub = src.get(start..start + len).unwrap_or(&[]);
                                for (d, &x) in dst_sub.iter_mut().zip(s_sub) {
                                    *d = x as f32;
                                }
                            },
                        );
                        out
                    } else {
                        let mut out = pool.take_f32(src.len());
                        out.extend(src.iter().map(|&x| x as f32));
                        out
                    };
                    TypedRegisterSlot::F32(out)
                }
                (ElementType::F32, ElementType::S32)
                    if typed_regs[s0].promote_to_f32_in_place(pool) =>
                {
                    let src = typed_regs[s0].as_f32_slice();
                    let mut out = pool.take_i32(src.len());
                    out.extend(src.iter().map(|&x| x as i32));
                    TypedRegisterSlot::I32(out)
                }
                (ElementType::F32, ElementType::U32)
                    if typed_regs[s0].promote_to_f32_in_place(pool) =>
                {
                    let src = typed_regs[s0].as_f32_slice();
                    let mut out = pool.take_u32(src.len());
                    out.extend(src.iter().map(|&x| x as u32));
                    TypedRegisterSlot::U32(out)
                }
                (ElementType::U32, ElementType::S32) | (ElementType::S32, ElementType::U32) => {
                    let mut cloned = typed_regs[s0].clone_pooled(pool);
                    let ok = if out_et == ElementType::S32 {
                        cloned.promote_to_i32_in_place(pool)
                    } else {
                        cloned.promote_to_u32_in_place(pool)
                    };
                    if !ok {
                        pool.recycle_slot(cloned);
                        return false;
                    }
                    cloned
                }
                (ElementType::Pred, ElementType::F32 | ElementType::S32 | ElementType::U32) => {
                    typed_regs[s0].ensure_bytes_in_place(pool);
                    let b = typed_regs[s0].as_bytes_slice();
                    match out_et {
                        ElementType::F32 => {
                            let mut out = pool.take_f32(b.len());
                            out.extend(b.iter().map(|&v| if v != 0 { 1.0_f32 } else { 0.0_f32 }));
                            TypedRegisterSlot::F32(out)
                        }
                        ElementType::S32 => {
                            let mut out = pool.take_i32(b.len());
                            out.extend(b.iter().map(|&v| i32::from(v != 0)));
                            TypedRegisterSlot::I32(out)
                        }
                        _ => {
                            let mut out = pool.take_u32(b.len());
                            out.extend(b.iter().map(|&v| u32::from(v != 0)));
                            TypedRegisterSlot::U32(out)
                        }
                    }
                }
                (
                    ElementType::Bf16 | ElementType::F8E4M3Fn | ElementType::F8E5M2,
                    ElementType::F32,
                ) => {
                    typed_regs[s0].ensure_bytes_in_place(pool);
                    let raw = typed_regs[s0].as_bytes_slice();
                    let out = super::emulator::unpack_bytes_to_f32(in_et, raw);
                    TypedRegisterSlot::F32(out)
                }
                (
                    ElementType::F32
                    | ElementType::Bf16
                    | ElementType::F8E4M3Fn
                    | ElementType::F8E5M2,
                    ElementType::Bf16 | ElementType::F8E4M3Fn,
                ) => {
                    let fast_opt = if in_et == ElementType::F32
                        && out_et == ElementType::Bf16
                        && matches!(typed_regs[s0], TypedRegisterSlot::F32(_))
                    {
                        let src_f32 = typed_regs[s0].as_f32_slice();
                        let out_len = src_f32.len().saturating_mul(2);
                        let mut out_b = pool.take_bytes(out_len);
                        out_b.resize(out_len, 0_u8);
                        super::emulator::quantize_f32_slice_to_bf16_bytes_with_isa(
                            src_f32,
                            &mut out_b,
                            super::emulator::SimdIsaLevel::detect_host(),
                        );
                        Some(out_b)
                    } else {
                        typed_regs[s0].ensure_bytes_in_place(pool);
                        let raw = typed_regs[s0].as_bytes_slice();
                        super::emulator::try_convert_fast_float_bytes(in_et, out_et, raw)
                    };
                    let Some(fast_bytes) = fast_opt else {
                        return false;
                    };
                    TypedRegisterSlot::Bytes(fast_bytes)
                }
                _ => return false,
            };
            self.pc = bundle.pc_offset;
            self.cycles_executed = self.cycles_executed.saturating_add(1);
            Self::store_typed_slot(typed_regs, bundle.output_slot, converted, pool);
            return true;
        }

        if bundle.opcode == TpuOpCode::Transpose
            && in_et == out_et
            && let Some(in_sh) = bundle.attrs.input_shapes.first()
            && in_sh.dims.len() == 2
            && bundle.attrs.permutation == [1, 0]
        {
            let rows = usize::try_from(in_sh.dims[0]).unwrap_or(0);
            let cols = usize::try_from(in_sh.dims[1]).unwrap_or(0);
            if in_et == ElementType::F32 && typed_regs[s0].promote_to_f32_in_place(pool) {
                let src = typed_regs[s0].as_f32_slice();
                if rows.saturating_mul(cols) == src.len() {
                    let mut out = pool.take_zeroed_f32(src.len());
                    super::emulator::transpose_2d_f32_into(src, rows, cols, &mut out);
                    self.pc = bundle.pc_offset;
                    self.cycles_executed = self.cycles_executed.saturating_add(1);
                    Self::store_typed_slot(
                        typed_regs,
                        bundle.output_slot,
                        TypedRegisterSlot::F32(out),
                        pool,
                    );
                    return true;
                }
            } else if matches!(in_et.byte_size(), 1 | 2 | 4 | 8) {
                let eb = in_et.byte_size();
                typed_regs[s0].ensure_bytes_in_place(pool);
                let raw = typed_regs[s0].as_bytes_slice();
                if rows.saturating_mul(cols).saturating_mul(eb) == raw.len() {
                    let transposed =
                        super::emulator::transpose_2d_fixed_elem_bytes(raw, rows, cols, eb)
                            .unwrap_or_default();
                    self.pc = bundle.pc_offset;
                    self.cycles_executed = self.cycles_executed.saturating_add(1);
                    Self::store_typed_slot(
                        typed_regs,
                        bundle.output_slot,
                        TypedRegisterSlot::Bytes(transposed),
                        pool,
                    );
                    return true;
                }
            }
        }

        if bundle.opcode == TpuOpCode::BroadcastInDim
            && in_et == out_et
            && let (Some(in_sh), Some(out_sh)) = (
                bundle.attrs.input_shapes.first(),
                bundle.attrs.output_shape.as_ref(),
            )
        {
            let count = out_sh.element_count();
            if in_sh.element_count() == 1 {
                let broadcasted = match out_et {
                    ElementType::F32 if typed_regs[s0].promote_to_f32_in_place(pool) => {
                        let val = typed_regs[s0]
                            .as_f32_slice()
                            .first()
                            .copied()
                            .unwrap_or(0.0_f32);
                        let mut out = pool.take_zeroed_f32(count);
                        if count >= 262_144 {
                            if val != 0.0_f32 || val.to_bits() != 0 {
                                let dst_base = out.as_mut_ptr() as usize;
                                let total = out.len();
                                super::global_gemm_worker_pool().execute_parallel_items(
                                    count,
                                    65_536,
                                    |start, cnt| {
                                        // SAFETY: Disjoint `[start .. start + len)` slice of `out`.
                                        let sub = unsafe {
                                            let len = cnt.min(total.saturating_sub(start));
                                            std::slice::from_raw_parts_mut(
                                                (dst_base as *mut f32).add(start),
                                                len,
                                            )
                                        };
                                        sub.fill(val);
                                    },
                                );
                            }
                        } else if val != 0.0_f32 || val.to_bits() != 0 {
                            out.fill(val);
                        }
                        TypedRegisterSlot::F32(out)
                    }
                    ElementType::U32 if typed_regs[s0].promote_to_u32_in_place(pool) => {
                        let val = typed_regs[s0]
                            .as_u32_slice()
                            .first()
                            .copied()
                            .unwrap_or(0_u32);
                        let mut out = pool.take_zeroed_u32(count);
                        if val != 0 {
                            out.fill(val);
                        }
                        TypedRegisterSlot::U32(out)
                    }
                    ElementType::S32 if typed_regs[s0].promote_to_i32_in_place(pool) => {
                        let val = typed_regs[s0]
                            .as_i32_slice()
                            .first()
                            .copied()
                            .unwrap_or(0_i32);
                        let mut out = pool.take_zeroed_i32(count);
                        if val != 0 {
                            out.fill(val);
                        }
                        TypedRegisterSlot::I32(out)
                    }
                    ElementType::Pred => {
                        typed_regs[s0].ensure_bytes_in_place(pool);
                        let val = u8::from(
                            typed_regs[s0]
                                .as_bytes_slice()
                                .first()
                                .copied()
                                .unwrap_or(0)
                                != 0,
                        );
                        let mut out = pool.take_zeroed_bytes(count);
                        if val != 0 {
                            out.fill(val);
                        }
                        TypedRegisterSlot::Bytes(out)
                    }
                    _ => return false,
                };
                self.pc = bundle.pc_offset;
                self.cycles_executed = self.cycles_executed.saturating_add(1);
                Self::store_typed_slot(typed_regs, bundle.output_slot, broadcasted, pool);
                return true;
            }
            if out_et == ElementType::F32
                && out_sh.dims.len() == 2
                && typed_regs[s0].promote_to_f32_in_place(pool)
            {
                let src = typed_regs[s0].as_f32_slice();
                let rows = usize::try_from(out_sh.dims[0]).unwrap_or(0);
                let cols = usize::try_from(out_sh.dims[1]).unwrap_or(0);
                let is_row = (in_sh.dims.len() == 1
                    && bundle.attrs.broadcast_dims == [0]
                    && src.len() == rows)
                    || (in_sh.dims.len() == 2
                        && bundle.attrs.broadcast_dims == [0, 1]
                        && in_sh.dims[0] == out_sh.dims[0]
                        && in_sh.dims[1] == 1
                        && src.len() == rows);
                let is_col = (in_sh.dims.len() == 1
                    && bundle.attrs.broadcast_dims == [1]
                    && src.len() == cols)
                    || (in_sh.dims.len() == 2
                        && bundle.attrs.broadcast_dims == [0, 1]
                        && in_sh.dims[0] == 1
                        && in_sh.dims[1] == out_sh.dims[1]
                        && src.len() == cols);
                if is_row {
                    let mut out = pool.take_f32(rows * cols);
                    for &v in src {
                        for _ in 0..cols {
                            out.push(v);
                        }
                    }
                    self.pc = bundle.pc_offset;
                    self.cycles_executed = self.cycles_executed.saturating_add(1);
                    Self::store_typed_slot(
                        typed_regs,
                        bundle.output_slot,
                        TypedRegisterSlot::F32(out),
                        pool,
                    );
                    return true;
                }
                if is_col {
                    let mut out = pool.take_f32(rows * cols);
                    for _ in 0..rows {
                        out.extend_from_slice(src);
                    }
                    self.pc = bundle.pc_offset;
                    self.cycles_executed = self.cycles_executed.saturating_add(1);
                    Self::store_typed_slot(
                        typed_regs,
                        bundle.output_slot,
                        TypedRegisterSlot::F32(out),
                        pool,
                    );
                    return true;
                }
            }
        }

        if bundle.opcode == TpuOpCode::Slice
            && in_et == out_et
            && matches!(in_et, ElementType::F32 | ElementType::Bf16)
            && bundle.attrs.slice_starts.len() == 2
            && bundle.attrs.slice_limits.len() == 2
            && bundle.attrs.slice_strides.iter().all(|&st| st <= 1)
            && let Some(in_sh) = bundle.attrs.input_shapes.first()
            && in_sh.dims.len() == 2
        {
            let in_r = usize::try_from(in_sh.dims[0]).unwrap_or(0);
            let in_c = usize::try_from(in_sh.dims[1]).unwrap_or(0);
            let r0 = bundle.attrs.slice_starts[0].min(in_r);
            let r1 = bundle.attrs.slice_limits[0].min(in_r).max(r0);
            let c0 = bundle.attrs.slice_starts[1].min(in_c);
            let c1 = bundle.attrs.slice_limits[1].min(in_c).max(c0);
            let sliced_slot = if in_et == ElementType::Bf16 {
                let src = typed_regs[s0].as_le_bytes_slice();
                let row_bytes = in_c * 2;
                let mut out = pool.take_bytes((r1 - r0) * (c1 - c0) * 2);
                for r in r0..r1 {
                    if let Some(sl) = src.get(r * row_bytes + c0 * 2..r * row_bytes + c1 * 2) {
                        out.extend_from_slice(sl);
                    }
                }
                TypedRegisterSlot::Bytes(out)
            } else if typed_regs[s0].promote_to_f32_in_place(pool) {
                let src = typed_regs[s0].as_f32_slice();
                let mut out = pool.take_f32((r1 - r0) * (c1 - c0));
                for r in r0..r1 {
                    if let Some(sl) = src.get(r * in_c + c0..r * in_c + c1) {
                        out.extend_from_slice(sl);
                    }
                }
                TypedRegisterSlot::F32(out)
            } else {
                return false;
            };
            self.pc = bundle.pc_offset;
            self.cycles_executed = self.cycles_executed.saturating_add(1);
            Self::store_typed_slot(typed_regs, bundle.output_slot, sliced_slot, pool);
            return true;
        }

        if bundle.opcode == TpuOpCode::Slice
            && in_et == out_et
            && bundle.attrs.slice_starts.len() == 1
            && bundle.attrs.slice_limits.len() == 1
            && bundle.attrs.slice_strides.first().copied().unwrap_or(1) == 1
            && bundle
                .attrs
                .input_shapes
                .first()
                .is_none_or(|s| s.dims.len() == 1)
        {
            let start = bundle.attrs.slice_starts[0];
            let limit = bundle.attrs.slice_limits[0];
            let sliced = match out_et {
                ElementType::U32 if typed_regs[s0].promote_to_u32_in_place(pool) => {
                    let src = typed_regs[s0].as_u32_slice();
                    let st = start.min(src.len());
                    let lim = limit.min(src.len()).max(st);
                    let mut out = pool.take_u32(lim - st);
                    out.extend_from_slice(&src[st..lim]);
                    TypedRegisterSlot::U32(out)
                }
                ElementType::S32 if typed_regs[s0].promote_to_i32_in_place(pool) => {
                    let src = typed_regs[s0].as_i32_slice();
                    let st = start.min(src.len());
                    let lim = limit.min(src.len()).max(st);
                    let mut out = pool.take_i32(lim - st);
                    out.extend_from_slice(&src[st..lim]);
                    TypedRegisterSlot::I32(out)
                }
                ElementType::F32 if typed_regs[s0].promote_to_f32_in_place(pool) => {
                    let src = typed_regs[s0].as_f32_slice();
                    let st = start.min(src.len());
                    let lim = limit.min(src.len()).max(st);
                    let mut out = pool.take_f32(lim - st);
                    out.extend_from_slice(&src[st..lim]);
                    TypedRegisterSlot::F32(out)
                }
                _ => return false,
            };
            self.pc = bundle.pc_offset;
            self.cycles_executed = self.cycles_executed.saturating_add(1);
            Self::store_typed_slot(typed_regs, bundle.output_slot, sliced, pool);
            return true;
        }
        false
    }

    /// Evaluates unary CHLO/transcendental ops (`F32`/`F64`) and unary bitwise/integer ops
    /// (`U32`/`S32`) directly over [`TypedRegisterSlot`] lanes.
    ///
    /// # Arguments
    ///
    /// * `bundle` - Unary [`TpuInstructionBundle`].
    /// * `in_et` - Resolved [`ElementType`] (`in_et == out_et`).
    /// * `s0` - Validated source register slot index.
    /// * `typed_regs` - Active [`TypedRegisterSlot`] register slice.
    /// * `pool` - Thread-local [`ExecutionScratchPool`].
    #[allow(
        clippy::too_many_lines,
        clippy::indexing_slicing,
        clippy::cast_possible_wrap,
        clippy::cast_sign_loss
    )]
    fn try_step_typed_unary_ext(
        &mut self,
        bundle: &TpuInstructionBundle,
        in_et: ElementType,
        s0: usize,
        typed_regs: &mut [TypedRegisterSlot],
        pool: &mut ExecutionScratchPool,
    ) -> bool {
        use crate::compiler::TpuOpCode;
        if matches!(bundle.opcode, TpuOpCode::Identity | TpuOpCode::Reshape)
            && matches!(
                in_et,
                ElementType::F32
                    | ElementType::F64
                    | ElementType::U32
                    | ElementType::S32
                    | ElementType::S64
            )
        {
            let cloned = typed_regs[s0].clone_pooled(pool);
            self.pc = bundle.pc_offset;
            self.cycles_executed = self.cycles_executed.saturating_add(1);
            Self::store_typed_slot(typed_regs, bundle.output_slot, cloned, pool);
            return true;
        }

        if in_et == ElementType::F32
            && matches!(
                bundle.opcode,
                TpuOpCode::Erf
                    | TpuOpCode::Erfc
                    | TpuOpCode::ErfInv
                    | TpuOpCode::Sinh
                    | TpuOpCode::Cosh
                    | TpuOpCode::Asinh
                    | TpuOpCode::Acosh
                    | TpuOpCode::Atanh
                    | TpuOpCode::Sine
                    | TpuOpCode::Cosine
                    | TpuOpCode::Asin
                    | TpuOpCode::Acos
                    | TpuOpCode::Atan
            )
            && typed_regs[s0].promote_to_f32_in_place(pool)
        {
            let src = typed_regs[s0].as_f32_slice();
            let mut out = pool.take_f32(src.len());
            match bundle.opcode {
                TpuOpCode::Sine => out.extend(src.iter().map(|&v| v.sin())),
                TpuOpCode::Cosine => out.extend(src.iter().map(|&v| v.cos())),
                TpuOpCode::Asin => out.extend(src.iter().map(|&v| v.clamp(-1.0, 1.0).asin())),
                TpuOpCode::Acos => out.extend(src.iter().map(|&v| v.clamp(-1.0, 1.0).acos())),
                TpuOpCode::Atan => out.extend(src.iter().map(|&v| v.atan())),
                _ => SimulatedTpuHal::eval_chlo_eup_slice_f32(bundle.opcode, src, &mut out),
            }
            self.pc = bundle.pc_offset;
            self.cycles_executed = self.cycles_executed.saturating_add(1);
            Self::store_typed_slot(
                typed_regs,
                bundle.output_slot,
                TypedRegisterSlot::F32(out),
                pool,
            );
            return true;
        }

        if in_et == ElementType::F64
            && matches!(
                bundle.opcode,
                TpuOpCode::Erf
                    | TpuOpCode::Erfc
                    | TpuOpCode::ErfInv
                    | TpuOpCode::Sinh
                    | TpuOpCode::Cosh
                    | TpuOpCode::Asinh
                    | TpuOpCode::Acosh
                    | TpuOpCode::Atanh
            )
            && typed_regs[s0].promote_to_f64_in_place(pool)
        {
            let src = typed_regs[s0].as_f64_slice();
            let mut out = pool.take_f64(src.len());
            SimulatedTpuHal::eval_chlo_eup_slice_f64(bundle.opcode, src, &mut out);
            self.pc = bundle.pc_offset;
            self.cycles_executed = self.cycles_executed.saturating_add(1);
            Self::store_typed_slot(
                typed_regs,
                bundle.output_slot,
                TypedRegisterSlot::F64(out),
                pool,
            );
            return true;
        }

        if in_et == ElementType::U32
            && matches!(
                bundle.opcode,
                TpuOpCode::Not
                    | TpuOpCode::NegF32
                    | TpuOpCode::PopulationCount
                    | TpuOpCode::CountLeadingZeros
            )
            && typed_regs[s0].promote_to_u32_in_place(pool)
        {
            let src = typed_regs[s0].as_u32_slice();
            let mut out = pool.take_u32(src.len());
            match bundle.opcode {
                TpuOpCode::Not => out.extend(src.iter().map(|&v| !v)),
                TpuOpCode::NegF32 => out.extend(src.iter().map(|&v| v.wrapping_neg())),
                TpuOpCode::PopulationCount => out.extend(src.iter().map(|&v| v.count_ones())),
                _ => out.extend(src.iter().map(|&v| v.leading_zeros())),
            }
            self.pc = bundle.pc_offset;
            self.cycles_executed = self.cycles_executed.saturating_add(1);
            Self::store_typed_slot(
                typed_regs,
                bundle.output_slot,
                TypedRegisterSlot::U32(out),
                pool,
            );
            return true;
        }

        if in_et == ElementType::S32
            && matches!(
                bundle.opcode,
                TpuOpCode::Not
                    | TpuOpCode::NegF32
                    | TpuOpCode::Abs
                    | TpuOpCode::PopulationCount
                    | TpuOpCode::CountLeadingZeros
            )
            && typed_regs[s0].promote_to_i32_in_place(pool)
        {
            let src = typed_regs[s0].as_i32_slice();
            let mut out = pool.take_i32(src.len());
            match bundle.opcode {
                TpuOpCode::Not => out.extend(src.iter().map(|&v| !v)),
                TpuOpCode::NegF32 => out.extend(src.iter().map(|&v| v.wrapping_neg())),
                TpuOpCode::Abs => out.extend(src.iter().map(|&v| v.wrapping_abs())),
                TpuOpCode::PopulationCount => {
                    out.extend(src.iter().map(|&v| (v as u32).count_ones() as i32));
                }
                _ => out.extend(src.iter().map(|&v| (v as u32).leading_zeros() as i32)),
            }
            self.pc = bundle.pc_offset;
            self.cycles_executed = self.cycles_executed.saturating_add(1);
            Self::store_typed_slot(
                typed_regs,
                bundle.output_slot,
                TypedRegisterSlot::I32(out),
                pool,
            );
            return true;
        }
        false
    }

    /// Evaluates binary arithmetic, bitwise, shift (with XLA overflow semantics), and comparison
    /// ops across `U32`, `S32`, `Pred`, and `F32` [`TypedRegisterSlot`] lanes (including scalar splat broadcast).
    ///
    /// # Arguments
    ///
    /// * `bundle` - Binary [`TpuInstructionBundle`].
    /// * `in_et` - Resolved input [`ElementType`].
    /// * `out_et` - Resolved output [`ElementType`].
    /// * `typed_regs` - Active [`TypedRegisterSlot`] register slice.
    /// * `pool` - Thread-local [`ExecutionScratchPool`].
    #[allow(
        clippy::too_many_lines,
        clippy::indexing_slicing,
        clippy::cast_sign_loss,
        clippy::cast_possible_wrap,
        clippy::float_cmp
    )]
    fn try_step_typed_binary_int_or_cmp(
        &mut self,
        bundle: &TpuInstructionBundle,
        in_et: ElementType,
        out_et: ElementType,
        typed_regs: &mut [TypedRegisterSlot],
        pool: &mut ExecutionScratchPool,
    ) -> bool {
        use crate::compiler::TpuOpCode;
        let s0 = bundle.operand_slots[0];
        let s1 = bundle.operand_slots[1];
        let is_cmp = matches!(
            bundle.opcode,
            TpuOpCode::CompareEq | TpuOpCode::CompareLt | TpuOpCode::CompareGt
        );
        if is_cmp && out_et != ElementType::Pred {
            return false;
        }
        if !is_cmp && in_et != out_et {
            return false;
        }

        if is_cmp && in_et == ElementType::F32 {
            if !typed_regs[s0].promote_to_f32_in_place(pool)
                || !typed_regs[s1].promote_to_f32_in_place(pool)
            {
                return false;
            }
            let lhs = typed_regs[s0].as_f32_slice();
            let rhs = typed_regs[s1].as_f32_slice();
            if lhs.len() != rhs.len() && lhs.len() != 1 && rhs.len() != 1 {
                return false;
            }
            let elem_len = lhs.len().max(rhs.len());
            let fa = lhs.first().copied().unwrap_or(0.0);
            let fb = rhs.first().copied().unwrap_or(0.0);
            let dir = bundle.attrs.comparison_direction.as_str();
            let opcode = bundle.opcode;
            let out = if elem_len >= 262_144 {
                let mut out = pool.take_zeroed_bytes(elem_len);
                let dst_base = out.as_mut_ptr() as usize;
                let total = out.len();
                super::global_gemm_worker_pool().execute_parallel_items(
                    elem_len,
                    65_536,
                    |start, cnt| {
                        let len = cnt.min(total.saturating_sub(start));
                        // SAFETY: Disjoint `[start .. start + len)` byte slice of `out`.
                        let dst_sub = unsafe {
                            std::slice::from_raw_parts_mut((dst_base as *mut u8).add(start), len)
                        };
                        for (off, slot_mut) in dst_sub.iter_mut().enumerate() {
                            let idx = start + off;
                            let lx = lhs.get(idx).copied().unwrap_or(fa);
                            let ry = rhs.get(idx).copied().unwrap_or(fb);
                            let bit = match (opcode, dir) {
                                (_, "NE") => lx != ry,
                                (_, "LE") => lx <= ry,
                                (_, "GE") => lx >= ry,
                                (TpuOpCode::CompareEq, _) => lx == ry,
                                (TpuOpCode::CompareLt, _) => lx < ry,
                                _ => lx > ry,
                            };
                            *slot_mut = u8::from(bit);
                        }
                    },
                );
                out
            } else {
                let mut out = pool.take_bytes(elem_len);
                for idx in 0..elem_len {
                    let lx = lhs.get(idx).copied().unwrap_or(fa);
                    let ry = rhs.get(idx).copied().unwrap_or(fb);
                    let bit = match (opcode, dir) {
                        (_, "NE") => lx != ry,
                        (_, "LE") => lx <= ry,
                        (_, "GE") => lx >= ry,
                        (TpuOpCode::CompareEq, _) => lx == ry,
                        (TpuOpCode::CompareLt, _) => lx < ry,
                        _ => lx > ry,
                    };
                    out.push(u8::from(bit));
                }
                out
            };
            self.pc = bundle.pc_offset;
            self.cycles_executed = self.cycles_executed.saturating_add(1);
            Self::store_typed_slot(
                typed_regs,
                bundle.output_slot,
                TypedRegisterSlot::Bytes(out),
                pool,
            );
            return true;
        }

        if in_et == ElementType::U32
            && (is_cmp
                || matches!(
                    bundle.opcode,
                    TpuOpCode::AddF32
                        | TpuOpCode::AddS32
                        | TpuOpCode::SubF32
                        | TpuOpCode::MulF32
                        | TpuOpCode::DivF32
                        | TpuOpCode::Rem
                        | TpuOpCode::MaxF32
                        | TpuOpCode::MinF32
                        | TpuOpCode::And
                        | TpuOpCode::Or
                        | TpuOpCode::XorBytes
                        | TpuOpCode::ShiftLeft
                        | TpuOpCode::ShiftRightLogical
                        | TpuOpCode::ShiftRightArithmetic
                ))
        {
            if !typed_regs[s0].promote_to_u32_in_place(pool)
                || !typed_regs[s1].promote_to_u32_in_place(pool)
            {
                return false;
            }
            let lhs = typed_regs[s0].as_u32_slice();
            let rhs = typed_regs[s1].as_u32_slice();
            if lhs.len() != rhs.len() && lhs.len() != 1 && rhs.len() != 1 {
                return false;
            }
            let elem_len = lhs.len().max(rhs.len());
            let fa = lhs.first().copied().unwrap_or(0);
            let fb = rhs.first().copied().unwrap_or(0);
            if is_cmp {
                let dir = bundle.attrs.comparison_direction.as_str();
                let mut out = pool.take_bytes(elem_len);
                for idx in 0..elem_len {
                    let lx = lhs.get(idx).copied().unwrap_or(fa);
                    let ry = rhs.get(idx).copied().unwrap_or(fb);
                    let bit = match (bundle.opcode, dir) {
                        (_, "NE") => lx != ry,
                        (_, "LE") => lx <= ry,
                        (_, "GE") => lx >= ry,
                        (TpuOpCode::CompareEq, _) => lx == ry,
                        (TpuOpCode::CompareLt, _) => lx < ry,
                        _ => lx > ry,
                    };
                    out.push(u8::from(bit));
                }
                self.pc = bundle.pc_offset;
                self.cycles_executed = self.cycles_executed.saturating_add(1);
                Self::store_typed_slot(
                    typed_regs,
                    bundle.output_slot,
                    TypedRegisterSlot::Bytes(out),
                    pool,
                );
                return true;
            }
            let eval_u32 = |lx: u32, ry: u32| -> u32 {
                match bundle.opcode {
                    TpuOpCode::AddF32 | TpuOpCode::AddS32 => lx.wrapping_add(ry),
                    TpuOpCode::SubF32 => lx.wrapping_sub(ry),
                    TpuOpCode::MulF32 => lx.wrapping_mul(ry),
                    TpuOpCode::DivF32 => lx.checked_div(ry).unwrap_or(u32::MAX),
                    TpuOpCode::Rem => lx.checked_rem(ry).unwrap_or(lx),
                    TpuOpCode::MaxF32 => lx.max(ry),
                    TpuOpCode::MinF32 => lx.min(ry),
                    TpuOpCode::And => lx & ry,
                    TpuOpCode::Or => lx | ry,
                    TpuOpCode::XorBytes => lx ^ ry,
                    TpuOpCode::ShiftLeft => {
                        if ry >= 32 {
                            0
                        } else {
                            lx << ry
                        }
                    }
                    _ => {
                        if ry >= 32 {
                            0
                        } else {
                            lx >> ry
                        }
                    }
                }
            };
            let mut out = pool.take_u32(elem_len);
            if lhs.len() == rhs.len() {
                out.extend(lhs.iter().zip(rhs).map(|(&lx, &ry)| eval_u32(lx, ry)));
            } else {
                for idx in 0..elem_len {
                    let lx = lhs.get(idx).copied().unwrap_or(fa);
                    let ry = rhs.get(idx).copied().unwrap_or(fb);
                    out.push(eval_u32(lx, ry));
                }
            }
            self.pc = bundle.pc_offset;
            self.cycles_executed = self.cycles_executed.saturating_add(1);
            Self::store_typed_slot(
                typed_regs,
                bundle.output_slot,
                TypedRegisterSlot::U32(out),
                pool,
            );
            return true;
        }

        if in_et == ElementType::S32
            && (is_cmp
                || matches!(
                    bundle.opcode,
                    TpuOpCode::AddF32
                        | TpuOpCode::AddS32
                        | TpuOpCode::SubF32
                        | TpuOpCode::MulF32
                        | TpuOpCode::DivF32
                        | TpuOpCode::Rem
                        | TpuOpCode::MaxF32
                        | TpuOpCode::MinF32
                        | TpuOpCode::And
                        | TpuOpCode::Or
                        | TpuOpCode::XorBytes
                        | TpuOpCode::ShiftLeft
                        | TpuOpCode::ShiftRightLogical
                        | TpuOpCode::ShiftRightArithmetic
                ))
        {
            if !typed_regs[s0].promote_to_i32_in_place(pool)
                || !typed_regs[s1].promote_to_i32_in_place(pool)
            {
                return false;
            }
            let lhs = typed_regs[s0].as_i32_slice();
            let rhs = typed_regs[s1].as_i32_slice();
            if lhs.len() != rhs.len() && lhs.len() != 1 && rhs.len() != 1 {
                return false;
            }
            let elem_len = lhs.len().max(rhs.len());
            let fa = lhs.first().copied().unwrap_or(0);
            let fb = rhs.first().copied().unwrap_or(0);
            if is_cmp {
                let dir = bundle.attrs.comparison_direction.as_str();
                let opcode = bundle.opcode;
                let out = if elem_len >= 262_144 {
                    let mut out = pool.take_zeroed_bytes(elem_len);
                    let dst_base = out.as_mut_ptr() as usize;
                    let total = out.len();
                    super::global_gemm_worker_pool().execute_parallel_items(
                        elem_len,
                        65_536,
                        |start, cnt| {
                            let len = cnt.min(total.saturating_sub(start));
                            // SAFETY: Disjoint `[start .. start + len)` byte slice of `out`.
                            let dst_sub = unsafe {
                                std::slice::from_raw_parts_mut(
                                    (dst_base as *mut u8).add(start),
                                    len,
                                )
                            };
                            for (off, slot_mut) in dst_sub.iter_mut().enumerate() {
                                let idx = start + off;
                                let lx = lhs.get(idx).copied().unwrap_or(fa);
                                let ry = rhs.get(idx).copied().unwrap_or(fb);
                                let bit = match (opcode, dir) {
                                    (_, "NE") => lx != ry,
                                    (_, "LE") => lx <= ry,
                                    (_, "GE") => lx >= ry,
                                    (TpuOpCode::CompareEq, _) => lx == ry,
                                    (TpuOpCode::CompareLt, _) => lx < ry,
                                    _ => lx > ry,
                                };
                                *slot_mut = u8::from(bit);
                            }
                        },
                    );
                    out
                } else {
                    let mut out = pool.take_bytes(elem_len);
                    for idx in 0..elem_len {
                        let lx = lhs.get(idx).copied().unwrap_or(fa);
                        let ry = rhs.get(idx).copied().unwrap_or(fb);
                        let bit = match (opcode, dir) {
                            (_, "NE") => lx != ry,
                            (_, "LE") => lx <= ry,
                            (_, "GE") => lx >= ry,
                            (TpuOpCode::CompareEq, _) => lx == ry,
                            (TpuOpCode::CompareLt, _) => lx < ry,
                            _ => lx > ry,
                        };
                        out.push(u8::from(bit));
                    }
                    out
                };
                self.pc = bundle.pc_offset;
                self.cycles_executed = self.cycles_executed.saturating_add(1);
                Self::store_typed_slot(
                    typed_regs,
                    bundle.output_slot,
                    TypedRegisterSlot::Bytes(out),
                    pool,
                );
                return true;
            }
            let opcode = bundle.opcode;
            let eval_i32 = |lx: i32, ry: i32| -> i32 {
                match opcode {
                    TpuOpCode::AddF32 | TpuOpCode::AddS32 => lx.wrapping_add(ry),
                    TpuOpCode::SubF32 => lx.wrapping_sub(ry),
                    TpuOpCode::MulF32 => lx.wrapping_mul(ry),
                    TpuOpCode::DivF32 => {
                        if ry == 0 {
                            -1
                        } else {
                            lx.wrapping_div(ry)
                        }
                    }
                    TpuOpCode::Rem => {
                        if ry == 0 {
                            lx
                        } else {
                            lx.wrapping_rem(ry)
                        }
                    }
                    TpuOpCode::MaxF32 => lx.max(ry),
                    TpuOpCode::MinF32 => lx.min(ry),
                    TpuOpCode::And => lx & ry,
                    TpuOpCode::Or => lx | ry,
                    TpuOpCode::XorBytes => lx ^ ry,
                    TpuOpCode::ShiftLeft => {
                        if (0..32).contains(&ry) {
                            ((lx as u32) << (ry as u32)) as i32
                        } else {
                            0
                        }
                    }
                    TpuOpCode::ShiftRightLogical => {
                        if (0..32).contains(&ry) {
                            ((lx as u32) >> (ry as u32)) as i32
                        } else {
                            0
                        }
                    }
                    _ => {
                        if ry < 0 {
                            0
                        } else if ry >= 32 {
                            if lx < 0 { -1 } else { 0 }
                        } else {
                            lx >> (ry as u32)
                        }
                    }
                }
            };
            let out = if elem_len >= 262_144 {
                let mut out = pool.take_zeroed_i32(elem_len);
                let dst_base = out.as_mut_ptr() as usize;
                let total = out.len();
                let same_len = lhs.len() == rhs.len();
                super::global_gemm_worker_pool().execute_parallel_items(
                    elem_len,
                    65_536,
                    |start, cnt| {
                        let len = cnt.min(total.saturating_sub(start));
                        // SAFETY: Disjoint `[start .. start + len)` slice of `out`.
                        let dst_sub = unsafe {
                            std::slice::from_raw_parts_mut((dst_base as *mut i32).add(start), len)
                        };
                        if same_len {
                            let l_sub = lhs.get(start..start + len).unwrap_or(&[]);
                            let r_sub = rhs.get(start..start + len).unwrap_or(&[]);
                            for ((slot_mut, &lx), &ry) in dst_sub.iter_mut().zip(l_sub).zip(r_sub) {
                                *slot_mut = eval_i32(lx, ry);
                            }
                        } else {
                            for (off, slot_mut) in dst_sub.iter_mut().enumerate() {
                                let idx = start + off;
                                let lx = lhs.get(idx).copied().unwrap_or(fa);
                                let ry = rhs.get(idx).copied().unwrap_or(fb);
                                *slot_mut = eval_i32(lx, ry);
                            }
                        }
                    },
                );
                out
            } else {
                let mut out = pool.take_i32(elem_len);
                if lhs.len() == rhs.len() {
                    out.extend(lhs.iter().zip(rhs).map(|(&lx, &ry)| eval_i32(lx, ry)));
                } else {
                    for idx in 0..elem_len {
                        let lx = lhs.get(idx).copied().unwrap_or(fa);
                        let ry = rhs.get(idx).copied().unwrap_or(fb);
                        out.push(eval_i32(lx, ry));
                    }
                }
                out
            };
            self.pc = bundle.pc_offset;
            self.cycles_executed = self.cycles_executed.saturating_add(1);
            Self::store_typed_slot(
                typed_regs,
                bundle.output_slot,
                TypedRegisterSlot::I32(out),
                pool,
            );
            return true;
        }

        if in_et == ElementType::Pred
            && (is_cmp
                || matches!(
                    bundle.opcode,
                    TpuOpCode::And | TpuOpCode::Or | TpuOpCode::XorBytes
                ))
        {
            typed_regs[s0].ensure_bytes_in_place(pool);
            typed_regs[s1].ensure_bytes_in_place(pool);
            let lhs = typed_regs[s0].as_bytes_slice();
            let rhs = typed_regs[s1].as_bytes_slice();
            if lhs.len() != rhs.len() && lhs.len() != 1 && rhs.len() != 1 {
                return false;
            }
            let elem_len = lhs.len().max(rhs.len());
            let fa = u8::from(lhs.first().copied().unwrap_or(0) != 0);
            let fb = u8::from(rhs.first().copied().unwrap_or(0) != 0);
            let dir = bundle.attrs.comparison_direction.as_str();
            let opcode = bundle.opcode;
            let eval_pred = |lx: u8, ry: u8| -> u8 {
                let bx = u8::from(lx != 0);
                let by = u8::from(ry != 0);
                if is_cmp {
                    let bit = match (opcode, dir) {
                        (_, "NE") => bx != by,
                        (_, "LE") => bx <= by,
                        (_, "GE") => bx >= by,
                        (TpuOpCode::CompareEq, _) => bx == by,
                        (TpuOpCode::CompareLt, _) => bx < by,
                        _ => bx > by,
                    };
                    u8::from(bit)
                } else {
                    match opcode {
                        TpuOpCode::And => bx & by,
                        TpuOpCode::Or => bx | by,
                        _ => bx ^ by,
                    }
                }
            };
            let out = if elem_len >= 262_144 {
                let mut out = pool.take_zeroed_bytes(elem_len);
                let dst_base = out.as_mut_ptr() as usize;
                let total = out.len();
                let same_len = lhs.len() == rhs.len();
                super::global_gemm_worker_pool().execute_parallel_items(
                    elem_len,
                    65_536,
                    |start, cnt| {
                        let len = cnt.min(total.saturating_sub(start));
                        // SAFETY: Disjoint `[start .. start + len)` byte slice of `out`.
                        let dst_sub = unsafe {
                            std::slice::from_raw_parts_mut((dst_base as *mut u8).add(start), len)
                        };
                        if same_len {
                            let l_sub = lhs.get(start..start + len).unwrap_or(&[]);
                            let r_sub = rhs.get(start..start + len).unwrap_or(&[]);
                            for ((slot_mut, &lx), &ry) in dst_sub.iter_mut().zip(l_sub).zip(r_sub) {
                                *slot_mut = eval_pred(lx, ry);
                            }
                        } else {
                            for (off, slot_mut) in dst_sub.iter_mut().enumerate() {
                                let idx = start + off;
                                let lx = lhs.get(idx).copied().unwrap_or(fa);
                                let ry = rhs.get(idx).copied().unwrap_or(fb);
                                *slot_mut = eval_pred(lx, ry);
                            }
                        }
                    },
                );
                out
            } else {
                let mut out = pool.take_bytes(elem_len);
                if lhs.len() == rhs.len() {
                    out.extend(lhs.iter().zip(rhs).map(|(&lx, &ry)| eval_pred(lx, ry)));
                } else {
                    for idx in 0..elem_len {
                        let lx = lhs.get(idx).copied().unwrap_or(fa);
                        let ry = rhs.get(idx).copied().unwrap_or(fb);
                        out.push(eval_pred(lx, ry));
                    }
                }
                out
            };
            self.pc = bundle.pc_offset;
            self.cycles_executed = self.cycles_executed.saturating_add(1);
            Self::store_typed_slot(
                typed_regs,
                bundle.output_slot,
                TypedRegisterSlot::Bytes(out),
                pool,
            );
            return true;
        }
        false
    }

    /// Evaluates a [`crate::compiler::TpuOpCode::FusedElementwise`] bundle in `4096`-element L1-cache
    /// strip-mined chunks directly over [`TypedRegisterSlot::F32`] and `Pred` [`TypedRegisterSlot::Bytes`]
    /// operands using `pool`'s persistent `strip_scratch` buffer (zero intermediate heap allocations).
    ///
    /// # Arguments
    ///
    /// * `bundle` - Fused [`TpuInstructionBundle`] carrying `attrs.fused_dag`.
    /// * `typed_regs` - Active [`TypedRegisterSlot`] register file.
    /// * `pool` - Thread-local [`ExecutionScratchPool`].
    #[allow(clippy::indexing_slicing)]
    fn try_step_fused_elementwise_typed(
        &mut self,
        bundle: &TpuInstructionBundle,
        typed_regs: &mut [TypedRegisterSlot],
        pool: &mut ExecutionScratchPool,
    ) -> bool {
        let Some(ref dag) = bundle.attrs.fused_dag else {
            return false;
        };
        if bundle.operand_slots.iter().any(|&s| s >= typed_regs.len()) {
            return false;
        }
        for (idx, &slot) in bundle.operand_slots.iter().enumerate() {
            let et = bundle
                .attrs
                .input_shapes
                .get(idx)
                .map_or(ElementType::F32, |s| s.element_type);
            if et == ElementType::Pred {
                typed_regs[slot].ensure_bytes_in_place(pool);
            } else if !typed_regs[slot].promote_to_f32_in_place(pool) {
                return false;
            }
        }
        let mut out = pool.take_zeroed_f32(dag.output_elems);
        let mut scratch = pool.take_strip_scratch();
        {
            let mut views: Vec<FusedExtInputView<'_>> =
                Vec::with_capacity(bundle.operand_slots.len());
            for (idx, &slot) in bundle.operand_slots.iter().enumerate() {
                let et = bundle
                    .attrs
                    .input_shapes
                    .get(idx)
                    .map_or(ElementType::F32, |s| s.element_type);
                if et == ElementType::Pred {
                    views.push(FusedExtInputView::PredBytes(
                        typed_regs[slot].as_bytes_slice(),
                    ));
                } else {
                    views.push(FusedExtInputView::F32(typed_regs[slot].as_f32_slice()));
                }
            }
            SimulatedTpuHal::eval_fused_elementwise_dag_f32(dag, &views, &mut scratch, &mut out);
        }
        pool.recycle_strip_scratch(scratch);
        self.pc = bundle.pc_offset;
        self.cycles_executed = self.cycles_executed.saturating_add(1);
        Self::store_typed_slot(
            typed_regs,
            bundle.output_slot,
            TypedRegisterSlot::F32(out),
            pool,
        );
        true
    }

    /// Evaluates [`crate::compiler::TpuOpCode::DiagonalExtract`], [`crate::compiler::TpuOpCode::TraceSum`],
    /// and [`crate::compiler::TpuOpCode::OuterProductF32`] directly on [`TypedRegisterSlot::F32`] buffers.
    ///
    /// # Arguments
    ///
    /// * `bundle` - Linear-algebra special [`TpuInstructionBundle`].
    /// * `in_et` - Primary input [`ElementType`].
    /// * `out_et` - Output [`ElementType`].
    /// * `typed_regs` - Active [`TypedRegisterSlot`] register file.
    /// * `pool` - Thread-local [`ExecutionScratchPool`].
    #[allow(clippy::indexing_slicing)]
    fn try_step_linalg_special_typed(
        &mut self,
        bundle: &TpuInstructionBundle,
        in_et: ElementType,
        out_et: ElementType,
        typed_regs: &mut [TypedRegisterSlot],
        pool: &mut ExecutionScratchPool,
    ) -> bool {
        use crate::compiler::TpuOpCode;
        if in_et != ElementType::F32 || out_et != ElementType::F32 {
            return false;
        }
        match bundle.opcode {
            TpuOpCode::DiagonalExtract | TpuOpCode::TraceSum => {
                let Some(&s0) = bundle.operand_slots.first() else {
                    return false;
                };
                if s0 >= typed_regs.len() || !typed_regs[s0].promote_to_f32_in_place(pool) {
                    return false;
                }
                let Some(in_sh) = bundle.attrs.input_shapes.first() else {
                    return false;
                };
                if in_sh.dims.len() != 2 {
                    return false;
                }
                let rows = usize::try_from(in_sh.dims[0]).unwrap_or(0);
                let cols = usize::try_from(in_sh.dims[1]).unwrap_or(0);
                let diag_len = rows.min(cols);
                let src = typed_regs[s0].as_f32_slice();
                let mut out = if bundle.opcode == TpuOpCode::DiagonalExtract {
                    let mut v = pool.take_f32(diag_len);
                    for i in 0..diag_len {
                        v.push(src.get(i * cols + i).copied().unwrap_or(0.0_f32));
                    }
                    v
                } else {
                    let mut v = pool.take_f32(1);
                    let sum: f32 = (0..diag_len)
                        .map(|i| src.get(i * cols + i).copied().unwrap_or(0.0_f32))
                        .sum();
                    v.push(sum);
                    v
                };
                if out.is_empty() {
                    out.push(0.0_f32);
                }
                self.pc = bundle.pc_offset;
                self.cycles_executed = self.cycles_executed.saturating_add(1);
                Self::store_typed_slot(
                    typed_regs,
                    bundle.output_slot,
                    TypedRegisterSlot::F32(out),
                    pool,
                );
                true
            }
            TpuOpCode::OuterProductF32 => {
                if bundle.operand_slots.len() != 2 {
                    return false;
                }
                let s0 = bundle.operand_slots[0];
                let s1 = bundle.operand_slots[1];
                if s0 >= typed_regs.len()
                    || s1 >= typed_regs.len()
                    || !typed_regs[s0].promote_to_f32_in_place(pool)
                    || !typed_regs[s1].promote_to_f32_in_place(pool)
                {
                    return false;
                }
                let lhs = typed_regs[s0].as_f32_slice();
                let rhs = typed_regs[s1].as_f32_slice();
                let mut out = pool.take_f32(lhs.len().saturating_mul(rhs.len()));
                for &x in lhs {
                    for &y in rhs {
                        out.push(x * y);
                    }
                }
                self.pc = bundle.pc_offset;
                self.cycles_executed = self.cycles_executed.saturating_add(1);
                Self::store_typed_slot(
                    typed_regs,
                    bundle.output_slot,
                    TypedRegisterSlot::F32(out),
                    pool,
                );
                true
            }
            _ => false,
        }
    }

    /// Evaluates [`crate::compiler::TpuOpCode::DotGeneralF32`] for all rank-2 (`[1]x[0]`, `[0]x[0]`,
    /// `[1]x[1]`, `[0]x[1]`) and rank-3 `[0]`-batched `F32` and `BF16` contractions via packed SIMD GEMM,
    /// including fused [`crate::types::FusionKind::OutputDotEpilogue`] chains when attached.
    ///
    /// # Arguments
    ///
    /// * `bundle` - `DotGeneralF32` [`TpuInstructionBundle`].
    /// * `in_et` - Primary input [`ElementType`].
    /// * `out_et` - Output [`ElementType`].
    /// * `typed_regs` - Active [`TypedRegisterSlot`] register file.
    /// * `pool` - Thread-local [`ExecutionScratchPool`].
    #[allow(clippy::too_many_lines, clippy::indexing_slicing)]
    fn try_step_dot_general_typed(
        &mut self,
        bundle: &TpuInstructionBundle,
        in_et: ElementType,
        out_et: ElementType,
        typed_regs: &mut [TypedRegisterSlot],
        pool: &mut ExecutionScratchPool,
    ) -> bool {
        let is_direct_bf16_out = in_et == ElementType::Bf16
            && out_et == ElementType::Bf16
            && bundle.attrs.fused_dag.is_none();
        if !matches!(in_et, ElementType::F32 | ElementType::Bf16)
            || (out_et != ElementType::F32 && !is_direct_bf16_out)
            || !matches!(
                bundle.attrs.precision_mode,
                crate::types::PrecisionMode::DefaultBf16 | crate::types::PrecisionMode::HighestF32
            )
            || bundle.operand_slots.len() < 2
            || bundle.attrs.input_shapes.len() < 2
            || bundle.operand_slots.iter().any(|&s| s >= typed_regs.len())
        {
            return false;
        }
        if bundle.operand_slots.len() > 2 && bundle.attrs.fused_dag.is_none() {
            return false;
        }
        let s_lhs = bundle.operand_slots[0];
        let s_rhs = bundle.operand_slots[1];
        let lhs_sh = &bundle.attrs.input_shapes[0];
        let rhs_sh = &bundle.attrs.input_shapes[1];
        if lhs_sh.element_type != in_et || rhs_sh.element_type != in_et {
            return false;
        }

        let (batch, m, k, n, tr_lhs, tr_rhs) = if bundle.attrs.dot_lhs_batch_dims.is_empty()
            && bundle.attrs.dot_rhs_batch_dims.is_empty()
            && lhs_sh.dims.len() == 2
            && rhs_sh.dims.len() == 2
            && bundle.attrs.dot_lhs_contracting_dims.len() == 1
            && bundle.attrs.dot_rhs_contracting_dims.len() == 1
        {
            let lc = bundle.attrs.dot_lhs_contracting_dims[0];
            let rc = bundle.attrs.dot_rhs_contracting_dims[0];
            if lc > 1 || rc > 1 {
                return false;
            }
            let l0 = usize::try_from(lhs_sh.dims[0]).unwrap_or(0);
            let l1 = usize::try_from(lhs_sh.dims[1]).unwrap_or(0);
            let r0 = usize::try_from(rhs_sh.dims[0]).unwrap_or(0);
            let r1 = usize::try_from(rhs_sh.dims[1]).unwrap_or(0);
            let (m_dim, k_lhs, lhs_needs_tr) = if lc == 1 {
                (l0, l1, false)
            } else {
                (l1, l0, true)
            };
            let (k_rhs, n_dim, rhs_needs_tr) = if rc == 0 {
                (r0, r1, false)
            } else {
                (r1, r0, true)
            };
            if k_lhs != k_rhs {
                return false;
            }
            (1_usize, m_dim, k_lhs, n_dim, lhs_needs_tr, rhs_needs_tr)
        } else if bundle.attrs.dot_lhs_batch_dims == [0]
            && bundle.attrs.dot_rhs_batch_dims == [0]
            && lhs_sh.dims.len() == 3
            && rhs_sh.dims.len() == 3
            && lhs_sh.dims[0] == rhs_sh.dims[0]
            && bundle.attrs.dot_lhs_contracting_dims.len() == 1
            && bundle.attrs.dot_rhs_contracting_dims.len() == 1
        {
            let lc = bundle.attrs.dot_lhs_contracting_dims[0];
            let rc = bundle.attrs.dot_rhs_contracting_dims[0];
            if !(1..=2).contains(&lc) || !(1..=2).contains(&rc) {
                return false;
            }
            let b_dim = usize::try_from(lhs_sh.dims[0]).unwrap_or(0);
            let l1 = usize::try_from(lhs_sh.dims[1]).unwrap_or(0);
            let l2 = usize::try_from(lhs_sh.dims[2]).unwrap_or(0);
            let r1 = usize::try_from(rhs_sh.dims[1]).unwrap_or(0);
            let r2 = usize::try_from(rhs_sh.dims[2]).unwrap_or(0);
            let (m_dim, k_lhs, lhs_needs_tr) = if lc == 2 {
                (l1, l2, false)
            } else {
                (l2, l1, true)
            };
            let (k_rhs, n_dim, rhs_needs_tr) = if rc == 1 {
                (r1, r2, false)
            } else {
                (r2, r1, true)
            };
            if k_lhs != k_rhs {
                return false;
            }
            (b_dim, m_dim, k_lhs, n_dim, lhs_needs_tr, rhs_needs_tr)
        } else {
            return false;
        };

        for (idx, &slot) in bundle.operand_slots.iter().enumerate() {
            let et = bundle
                .attrs
                .input_shapes
                .get(idx)
                .map_or(ElementType::F32, |s| s.element_type);
            if matches!(et, ElementType::Bf16 | ElementType::Pred) {
                typed_regs[slot].ensure_bytes_in_place(pool);
            } else if !typed_regs[slot].promote_to_f32_in_place(pool) {
                return false;
            }
        }

        let gemm_out = {
            let elem_bytes = if in_et == ElementType::Bf16 { 2 } else { 4 };
            let lhs_raw = typed_regs[s_lhs].as_le_bytes_slice();
            let rhs_raw = typed_regs[s_rhs].as_le_bytes_slice();
            let out_len = batch * m * n;
            if lhs_raw.len() != batch * m * k * elem_bytes
                || rhs_raw.len() != batch * k * n * elem_bytes
            {
                return false;
            }
            let lhs_strides = [
                m * k,
                if tr_lhs { 1 } else { k },
                if tr_lhs { m } else { 1 },
            ];
            let rhs_strides = [
                k * n,
                if tr_rhs { 1 } else { n },
                if tr_rhs { k } else { 1 },
            ];
            if is_direct_bf16_out {
                let mut out_b = pool.take_bytes(out_len * 2);
                out_b.resize(out_len * 2, 0_u8);
                super::emulator::tiled_gemm::batched_bf16_pair_gemm_bytes_into_bf16_bytes(
                    in_et,
                    lhs_raw,
                    rhs_raw,
                    batch,
                    m,
                    k,
                    n,
                    lhs_strides,
                    rhs_strides,
                    super::emulator::tiled_gemm::SimdIsaLevel::detect_host(),
                    &mut out_b,
                );
                self.pc = bundle.pc_offset;
                self.cycles_executed = self.cycles_executed.saturating_add(8);
                Self::store_typed_slot(
                    typed_regs,
                    bundle.output_slot,
                    TypedRegisterSlot::Bytes(out_b),
                    pool,
                );
                return true;
            }
            let mut out = pool.take_f32(out_len);
            out.resize(out_len, 0.0_f32);
            super::emulator::tiled_gemm::batched_strided_gemm_bytes_into_f32(
                in_et,
                lhs_raw,
                rhs_raw,
                batch,
                m,
                k,
                n,
                lhs_strides,
                rhs_strides,
                bundle.attrs.precision_mode,
                None,
                &mut out,
            );
            out
        };

        let final_out = if let Some(ref dag) = bundle.attrs.fused_dag {
            let mut ep_out = pool.take_f32(dag.output_elems);
            ep_out.resize(dag.output_elems, 0.0_f32);
            let mut scratch = pool.take_strip_scratch();
            {
                let extra_slots = bundle.operand_slots.get(2..).unwrap_or(&[]);
                let mut views: Vec<FusedExtInputView<'_>> =
                    Vec::with_capacity(1 + extra_slots.len());
                views.push(FusedExtInputView::F32(&gemm_out));
                for (e_i, &slot) in extra_slots.iter().enumerate() {
                    let et = bundle
                        .attrs
                        .input_shapes
                        .get(2 + e_i)
                        .map_or(ElementType::F32, |s| s.element_type);
                    if et == ElementType::Pred {
                        views.push(FusedExtInputView::PredBytes(
                            typed_regs[slot].as_bytes_slice(),
                        ));
                    } else {
                        views.push(FusedExtInputView::F32(typed_regs[slot].as_f32_slice()));
                    }
                }
                SimulatedTpuHal::eval_fused_elementwise_dag_f32(
                    dag,
                    &views,
                    &mut scratch,
                    &mut ep_out,
                );
            }
            pool.recycle_strip_scratch(scratch);
            pool.recycle_f32(gemm_out);
            ep_out
        } else {
            gemm_out
        };

        self.pc = bundle.pc_offset;
        self.cycles_executed = self.cycles_executed.saturating_add(8);
        Self::store_typed_slot(
            typed_regs,
            bundle.output_slot,
            TypedRegisterSlot::F32(final_out),
            pool,
        );
        true
    }

    /// Validates broadcast-compatible ternary operand lengths (`(a, b, c)` each equal to `n` or `1`
    /// with `n > 0`), returning `Some(n)` when valid.
    ///
    /// # Arguments
    ///
    /// * `a_len` - First operand element length.
    /// * `b_len` - Second operand element length.
    /// * `c_len` - Third operand element length.
    #[inline]
    fn valid_ternary_broadcast_lens(a_len: usize, b_len: usize, c_len: usize) -> Option<usize> {
        let n = a_len.max(b_len).max(c_len);
        (n > 0
            && (a_len == n || a_len == 1)
            && (b_len == n || b_len == 1)
            && (c_len == n || c_len == 1))
            .then_some(n)
    }

    /// Evaluates 3-operand [`crate::compiler::TpuOpCode::Select`] and [`crate::compiler::TpuOpCode::Clamp`]
    /// directly over [`TypedRegisterSlot`] lanes (including scalar broadcast operands).
    ///
    /// # Arguments
    ///
    /// * `bundle` - Ternary [`TpuInstructionBundle`].
    /// * `out_et` - Output [`ElementType`].
    /// * `typed_regs` - Active [`TypedRegisterSlot`] register file.
    /// * `pool` - Thread-local [`ExecutionScratchPool`].
    #[allow(clippy::indexing_slicing, clippy::too_many_lines)]
    fn try_step_typed_ternary(
        &mut self,
        bundle: &TpuInstructionBundle,
        out_et: ElementType,
        typed_regs: &mut [TypedRegisterSlot],
        pool: &mut ExecutionScratchPool,
    ) -> bool {
        use crate::compiler::TpuOpCode;
        if bundle.operand_slots.len() != 3
            || !matches!(
                out_et,
                ElementType::F32 | ElementType::S32 | ElementType::U32 | ElementType::Pred
            )
            || bundle.operand_slots.iter().any(|&s| s >= typed_regs.len())
        {
            return false;
        }
        let s0 = bundle.operand_slots[0];
        let s1 = bundle.operand_slots[1];
        let s2 = bundle.operand_slots[2];
        if bundle.opcode == TpuOpCode::Select {
            typed_regs[s0].ensure_bytes_in_place(pool);
            if out_et == ElementType::S32 {
                if !typed_regs[s1].promote_to_i32_in_place(pool)
                    || !typed_regs[s2].promote_to_i32_in_place(pool)
                {
                    return false;
                }
                let cond = typed_regs[s0].as_bytes_slice();
                let t_vals = typed_regs[s1].as_i32_slice();
                let f_vals = typed_regs[s2].as_i32_slice();
                let Some(n) =
                    Self::valid_ternary_broadcast_lens(cond.len(), t_vals.len(), f_vals.len())
                else {
                    return false;
                };
                let c0 = cond.first().copied().unwrap_or(0);
                let t0 = t_vals.first().copied().unwrap_or(0);
                let f0 = f_vals.first().copied().unwrap_or(0);
                let out = if n >= 262_144 {
                    let mut out = pool.take_zeroed_i32(n);
                    let dst_base = out.as_mut_ptr() as usize;
                    let total = out.len();
                    super::global_gemm_worker_pool().execute_parallel_items(
                        n,
                        65_536,
                        |start, cnt| {
                            let len = cnt.min(total.saturating_sub(start));
                            // SAFETY: Disjoint `[start .. start + len)` slice of `out`.
                            let dst_sub = unsafe {
                                std::slice::from_raw_parts_mut(
                                    (dst_base as *mut i32).add(start),
                                    len,
                                )
                            };
                            for (off, slot_mut) in dst_sub.iter_mut().enumerate() {
                                let i = start + off;
                                let c = cond.get(i).copied().unwrap_or(c0);
                                let tv = t_vals.get(i).copied().unwrap_or(t0);
                                let fv = f_vals.get(i).copied().unwrap_or(f0);
                                *slot_mut = if c != 0 { tv } else { fv };
                            }
                        },
                    );
                    out
                } else {
                    let mut out = pool.take_i32(n);
                    for i in 0..n {
                        let c = cond.get(i).copied().unwrap_or(c0);
                        let tv = t_vals.get(i).copied().unwrap_or(t0);
                        let fv = f_vals.get(i).copied().unwrap_or(f0);
                        out.push(if c != 0 { tv } else { fv });
                    }
                    out
                };
                self.pc = bundle.pc_offset;
                self.cycles_executed = self.cycles_executed.saturating_add(1);
                Self::store_typed_slot(
                    typed_regs,
                    bundle.output_slot,
                    TypedRegisterSlot::I32(out),
                    pool,
                );
                return true;
            }
            if out_et == ElementType::U32 {
                if !typed_regs[s1].promote_to_u32_in_place(pool)
                    || !typed_regs[s2].promote_to_u32_in_place(pool)
                {
                    return false;
                }
                let cond = typed_regs[s0].as_bytes_slice();
                let t_vals = typed_regs[s1].as_u32_slice();
                let f_vals = typed_regs[s2].as_u32_slice();
                let Some(n) =
                    Self::valid_ternary_broadcast_lens(cond.len(), t_vals.len(), f_vals.len())
                else {
                    return false;
                };
                let c0 = cond.first().copied().unwrap_or(0);
                let t0 = t_vals.first().copied().unwrap_or(0);
                let f0 = f_vals.first().copied().unwrap_or(0);
                let mut out = pool.take_u32(n);
                for i in 0..n {
                    let c = cond.get(i).copied().unwrap_or(c0);
                    let tv = t_vals.get(i).copied().unwrap_or(t0);
                    let fv = f_vals.get(i).copied().unwrap_or(f0);
                    out.push(if c != 0 { tv } else { fv });
                }
                self.pc = bundle.pc_offset;
                self.cycles_executed = self.cycles_executed.saturating_add(1);
                Self::store_typed_slot(
                    typed_regs,
                    bundle.output_slot,
                    TypedRegisterSlot::U32(out),
                    pool,
                );
                return true;
            }
            if out_et == ElementType::Pred {
                typed_regs[s1].ensure_bytes_in_place(pool);
                typed_regs[s2].ensure_bytes_in_place(pool);
                let cond = typed_regs[s0].as_bytes_slice();
                let t_vals = typed_regs[s1].as_bytes_slice();
                let f_vals = typed_regs[s2].as_bytes_slice();
                let Some(n) =
                    Self::valid_ternary_broadcast_lens(cond.len(), t_vals.len(), f_vals.len())
                else {
                    return false;
                };
                let c0 = cond.first().copied().unwrap_or(0);
                let t0 = t_vals.first().copied().unwrap_or(0);
                let f0 = f_vals.first().copied().unwrap_or(0);
                let mut out = pool.take_bytes(n);
                for i in 0..n {
                    let c = cond.get(i).copied().unwrap_or(c0);
                    let tv = t_vals.get(i).copied().unwrap_or(t0);
                    let fv = f_vals.get(i).copied().unwrap_or(f0);
                    out.push(u8::from((if c != 0 { tv } else { fv }) != 0));
                }
                self.pc = bundle.pc_offset;
                self.cycles_executed = self.cycles_executed.saturating_add(1);
                Self::store_typed_slot(
                    typed_regs,
                    bundle.output_slot,
                    TypedRegisterSlot::Bytes(out),
                    pool,
                );
                return true;
            }
            if !typed_regs[s1].promote_to_f32_in_place(pool)
                || !typed_regs[s2].promote_to_f32_in_place(pool)
            {
                return false;
            }
            let cond = typed_regs[s0].as_bytes_slice();
            let t_vals = typed_regs[s1].as_f32_slice();
            let f_vals = typed_regs[s2].as_f32_slice();
            let Some(n) =
                Self::valid_ternary_broadcast_lens(cond.len(), t_vals.len(), f_vals.len())
            else {
                return false;
            };
            let c0 = cond.first().copied().unwrap_or(0);
            let t0 = t_vals.first().copied().unwrap_or(0.0);
            let f0 = f_vals.first().copied().unwrap_or(0.0);
            let out = if n >= 262_144 {
                let mut out = pool.take_zeroed_f32(n);
                let dst_base = out.as_mut_ptr() as usize;
                let total = out.len();
                super::global_gemm_worker_pool().execute_parallel_items(n, 65_536, |start, cnt| {
                    let len = cnt.min(total.saturating_sub(start));
                    // SAFETY: Disjoint `[start .. start + len)` slice of `out`.
                    let dst_sub = unsafe {
                        std::slice::from_raw_parts_mut((dst_base as *mut f32).add(start), len)
                    };
                    for (off, slot_mut) in dst_sub.iter_mut().enumerate() {
                        let i = start + off;
                        let c = cond.get(i).copied().unwrap_or(c0);
                        let tv = t_vals.get(i).copied().unwrap_or(t0);
                        let fv = f_vals.get(i).copied().unwrap_or(f0);
                        *slot_mut = if c != 0 { tv } else { fv };
                    }
                });
                out
            } else {
                let mut out = pool.take_f32(n);
                for i in 0..n {
                    let c = cond.get(i).copied().unwrap_or(c0);
                    let tv = t_vals.get(i).copied().unwrap_or(t0);
                    let fv = f_vals.get(i).copied().unwrap_or(f0);
                    out.push(if c != 0 { tv } else { fv });
                }
                out
            };
            self.pc = bundle.pc_offset;
            self.cycles_executed = self.cycles_executed.saturating_add(1);
            Self::store_typed_slot(
                typed_regs,
                bundle.output_slot,
                TypedRegisterSlot::F32(out),
                pool,
            );
            return true;
        }
        if bundle.opcode == TpuOpCode::Clamp && out_et == ElementType::F32 {
            if !typed_regs[s0].promote_to_f32_in_place(pool)
                || !typed_regs[s1].promote_to_f32_in_place(pool)
                || !typed_regs[s2].promote_to_f32_in_place(pool)
            {
                return false;
            }
            let lo_v = typed_regs[s0].as_f32_slice();
            let mid_v = typed_regs[s1].as_f32_slice();
            let hi_v = typed_regs[s2].as_f32_slice();
            let Some(n) = Self::valid_ternary_broadcast_lens(lo_v.len(), mid_v.len(), hi_v.len())
            else {
                return false;
            };
            let l0 = lo_v.first().copied().unwrap_or(0.0);
            let m0 = mid_v.first().copied().unwrap_or(0.0);
            let h0 = hi_v.first().copied().unwrap_or(0.0);
            let mut out = pool.take_f32(n);
            for i in 0..n {
                let a = lo_v.get(i).copied().unwrap_or(l0);
                let b = mid_v.get(i).copied().unwrap_or(m0);
                let c = hi_v.get(i).copied().unwrap_or(h0);
                let lo = a.min(c);
                let hi = a.max(c);
                out.push(b.max(lo).min(hi));
            }
            self.pc = bundle.pc_offset;
            self.cycles_executed = self.cycles_executed.saturating_add(1);
            Self::store_typed_slot(
                typed_regs,
                bundle.output_slot,
                TypedRegisterSlot::F32(out),
                pool,
            );
            return true;
        }
        false
    }

    /// Evaluates common straight-line `F32`, `Bf16`, `F64`, `S32`, `U32`, and `S64` elementwise,
    /// fused PRNG, CHLO transcendental, bitwise, and strided reduction bundles directly over
    /// [`TypedRegisterSlot`] lanes backed by `pool`.
    ///
    /// # Arguments
    ///
    /// * `bundle` - Lowered [`TpuInstructionBundle`] to evaluate.
    /// * `default_elem_type` - Fallback [`ElementType`] when shapes are omitted.
    /// * `typed_regs` - Mutable slice of active [`TypedRegisterSlot`] registers.
    /// * `pool` - Thread-local [`ExecutionScratchPool`] providing scratch vectors.
    #[allow(clippy::too_many_lines, clippy::indexing_slicing)]
    fn try_step_typed_bundle(
        &mut self,
        bundle: &TpuInstructionBundle,
        default_elem_type: ElementType,
        typed_regs: &mut [TypedRegisterSlot],
        pool: &mut ExecutionScratchPool,
    ) -> bool {
        use crate::compiler::TpuOpCode;
        if !bundle.attrs.extra_output_shapes.is_empty() {
            return false;
        }
        if bundle.opcode == TpuOpCode::Threefry2x32Fused {
            return self.try_step_threefry_fused_typed(bundle, typed_regs, pool);
        }
        if bundle.opcode == TpuOpCode::FusedElementwise {
            return self.try_step_fused_elementwise_typed(bundle, typed_regs, pool);
        }
        let out_et = bundle
            .attrs
            .output_shape
            .as_ref()
            .map_or(default_elem_type, |s| s.element_type);
        let in_et = bundle
            .attrs
            .input_shapes
            .first()
            .map_or(out_et, |s| s.element_type);

        if bundle.opcode == TpuOpCode::FlashAttentionFused
            && out_et == ElementType::F32
            && bundle.attrs.slice_limits.is_empty()
            && bundle.operand_slots.len() >= 3
            && bundle.operand_slots.iter().all(|&s| s < typed_regs.len())
            && let Some(ref fa) = bundle.attrs.flash_attention
        {
            let sq = bundle.operand_slots[0];
            let sk = bundle.operand_slots[1];
            let sv = bundle.operand_slots[2];
            let q_et = bundle
                .attrs
                .input_shapes
                .first()
                .map_or(in_et, |s| s.element_type);
            let k_et = bundle
                .attrs
                .input_shapes
                .get(1)
                .map_or(q_et, |s| s.element_type);
            let v_et = bundle
                .attrs
                .input_shapes
                .get(2)
                .map_or(k_et, |s| s.element_type);
            let unpack_reg = |reg: &mut TypedRegisterSlot,
                              et: ElementType,
                              p: &mut ExecutionScratchPool|
             -> Vec<f32> {
                if et == ElementType::F32 && reg.promote_to_f32_in_place(p) {
                    reg.as_f32_slice().to_vec()
                } else {
                    reg.ensure_bytes_in_place(p);
                    super::emulator::unpack_bytes_to_f32(et, reg.as_bytes_slice())
                }
            };
            let q_vec = unpack_reg(&mut typed_regs[sq], q_et, pool);
            let k_vec = unpack_reg(&mut typed_regs[sk], k_et, pool);
            let v_vec = unpack_reg(&mut typed_regs[sv], v_et, pool);
            let mask_opt = if let Some(&sm) = bundle.operand_slots.get(3) {
                typed_regs[sm].ensure_bytes_in_place(pool);
                let mdims = bundle
                    .attrs
                    .input_shapes
                    .get(3)
                    .map_or(&[][..], |s| s.dims.as_slice());
                Some((typed_regs[sm].as_bytes_slice(), mdims))
            } else {
                None
            };
            let out_f32 = super::emulator::eval_flash_attention_fused_f32(
                fa, &q_vec, &k_vec, &v_vec, mask_opt,
            );
            self.pc = bundle.pc_offset;
            self.cycles_executed = self.cycles_executed.saturating_add(16);
            Self::store_typed_slot(
                typed_regs,
                bundle.output_slot,
                TypedRegisterSlot::F32(out_f32),
                pool,
            );
            return true;
        }

        if bundle.opcode == TpuOpCode::SlicedDiagonalDot
            && out_et == ElementType::F32
            && bundle.operand_slots.len() == 2
            && bundle.operand_slots.iter().all(|&s| s < typed_regs.len())
            && let Some(ref sd) = bundle.attrs.sliced_diagonal_dot
        {
            let sl = bundle.operand_slots[0];
            let sr = bundle.operand_slots[1];
            let lhs_et = bundle
                .attrs
                .input_shapes
                .first()
                .map_or(in_et, |s| s.element_type);
            let rhs_et = bundle
                .attrs
                .input_shapes
                .get(1)
                .map_or(lhs_et, |s| s.element_type);
            typed_regs[sl].ensure_bytes_in_place(pool);
            typed_regs[sr].ensure_bytes_in_place(pool);
            let out_f32 = super::emulator::eval_sliced_diagonal_dot_to_f32(
                sd,
                lhs_et,
                typed_regs[sl].as_bytes_slice(),
                rhs_et,
                typed_regs[sr].as_bytes_slice(),
                bundle.attrs.precision_mode,
            );
            self.pc = bundle.pc_offset;
            self.cycles_executed = self.cycles_executed.saturating_add(4);
            Self::store_typed_slot(
                typed_regs,
                bundle.output_slot,
                TypedRegisterSlot::F32(out_f32),
                pool,
            );
            return true;
        }

        if matches!(
            bundle.opcode,
            TpuOpCode::DiagonalExtract | TpuOpCode::TraceSum | TpuOpCode::OuterProductF32
        ) {
            return self.try_step_linalg_special_typed(bundle, in_et, out_et, typed_regs, pool);
        }
        if bundle.opcode == TpuOpCode::DotGeneralF32 {
            return self.try_step_dot_general_typed(bundle, in_et, out_et, typed_regs, pool);
        }
        if matches!(bundle.opcode, TpuOpCode::Select | TpuOpCode::Clamp) {
            return self.try_step_typed_ternary(bundle, out_et, typed_regs, pool);
        }

        if bundle.opcode == TpuOpCode::Constant && bundle.attrs.has_constant_payload() {
            let c_payload = bundle.attrs.constant_payload();
            let mut buf = pool.take_bytes(c_payload.len());
            buf.extend_from_slice(c_payload);
            self.pc = bundle.pc_offset;
            self.cycles_executed = self.cycles_executed.saturating_add(1);
            Self::store_typed_slot(
                typed_regs,
                bundle.output_slot,
                TypedRegisterSlot::Bytes(buf),
                pool,
            );
            return true;
        }

        if matches!(
            bundle.opcode,
            TpuOpCode::ReduceSumF32 | TpuOpCode::ReduceMax | TpuOpCode::ReduceMin
        ) && in_et == ElementType::F32
            && out_et == ElementType::F32
            && !bundle.attrs.reduce_dims.is_empty()
            && let Some(&s0) = bundle.operand_slots.first()
            && s0 < typed_regs.len()
            && typed_regs[s0].promote_to_f32_in_place(pool)
        {
            let src = typed_regs[s0].as_f32_slice();
            let plan = StridedReductionPlan::from_attrs(src.len(), &bundle.attrs);
            let read_f = |i: usize| src.get(i).copied().unwrap_or(0.0_f32);
            let eff_op = match bundle.opcode {
                TpuOpCode::ReduceMax => CollectiveReductionOp::Max,
                TpuOpCode::ReduceMin => CollectiveReductionOp::Min,
                _ => bundle.attrs.reduce_op_kind,
            };
            let out_vec = match eff_op {
                CollectiveReductionOp::Max => {
                    plan.execute(src.len(), f32::NEG_INFINITY, read_f, f32::max)
                }
                CollectiveReductionOp::Min => {
                    plan.execute(src.len(), f32::INFINITY, read_f, f32::min)
                }
                CollectiveReductionOp::Product => {
                    plan.execute(src.len(), 1.0_f32, read_f, |a, b| a * b)
                }
                CollectiveReductionOp::Sum => {
                    plan.execute(src.len(), 0.0_f32, read_f, |a, b| a + b)
                }
            };
            self.pc = bundle.pc_offset;
            self.cycles_executed = self.cycles_executed.saturating_add(1);
            Self::store_typed_slot(
                typed_regs,
                bundle.output_slot,
                TypedRegisterSlot::F32(out_vec),
                pool,
            );
            return true;
        }

        if !bundle.attrs.reduce_dims.is_empty() || !bundle.attrs.sub_computations.is_empty() {
            return false;
        }

        if self.try_step_typed_convert_or_shape(bundle, in_et, out_et, typed_regs, pool) {
            return true;
        }

        if bundle.operand_slots.len() == 1 {
            if in_et != out_et {
                return false;
            }
            let s0 = bundle.operand_slots[0];
            if s0 >= typed_regs.len() {
                return false;
            }
            if self.try_step_typed_unary_ext(bundle, in_et, s0, typed_regs, pool) {
                return true;
            }
            if in_et == ElementType::F32
                && matches!(
                    bundle.opcode,
                    TpuOpCode::NegF32
                        | TpuOpCode::Abs
                        | TpuOpCode::Floor
                        | TpuOpCode::Ceil
                        | TpuOpCode::Sqrt
                        | TpuOpCode::Rsqrt
                        | TpuOpCode::ExpF32
                        | TpuOpCode::Expm1
                        | TpuOpCode::Log
                        | TpuOpCode::Log1p
                        | TpuOpCode::TanhF32
                        | TpuOpCode::Logistic
                )
                && typed_regs[s0].promote_to_f32_in_place(pool)
            {
                let src = typed_regs[s0].as_f32_slice();
                let vpu_prof = super::vpu_eup_rom::active_vpu_transcendental_profile();
                let mut out = pool.take_f32(src.len());
                match bundle.opcode {
                    TpuOpCode::NegF32 => out.extend(src.iter().map(|&v| -v)),
                    TpuOpCode::Abs => out.extend(src.iter().map(|&v| v.abs())),
                    TpuOpCode::Floor => out.extend(src.iter().map(|&v| v.floor())),
                    TpuOpCode::Ceil => out.extend(src.iter().map(|&v| v.ceil())),
                    TpuOpCode::Sqrt => out.extend(src.iter().map(|&v| v.max(0.0).sqrt())),
                    TpuOpCode::Rsqrt => out.extend(src.iter().map(|&v| 1.0 / v.max(1e-12).sqrt())),
                    TpuOpCode::ExpF32 => out.extend(
                        src.iter()
                            .map(|&v| super::vpu_eup_rom::eval_exp_with_profile_f32(vpu_prof, v)),
                    ),
                    TpuOpCode::Expm1 => {
                        out.extend(
                            src.iter()
                                .copied()
                                .map(SimulatedTpuHal::eval_expm1_taylor_pade_f32),
                        );
                    }
                    TpuOpCode::Log => {
                        out.extend(src.iter().copied().map(SimulatedTpuHal::eval_log_ieee_f32));
                    }
                    TpuOpCode::Log1p => {
                        out.extend(
                            src.iter()
                                .copied()
                                .map(SimulatedTpuHal::eval_log1p_taylor_pade_f32),
                        );
                    }
                    TpuOpCode::TanhF32 => out.extend(
                        src.iter()
                            .map(|&v| super::vpu_eup_rom::eval_tanh_with_profile_f32(vpu_prof, v)),
                    ),
                    _ => {
                        out.extend(src.iter().map(|&v| {
                            super::vpu_eup_rom::eval_logistic_with_profile_f32(vpu_prof, v)
                        }));
                    }
                }
                self.pc = bundle.pc_offset;
                self.cycles_executed = self.cycles_executed.saturating_add(1);
                Self::store_typed_slot(
                    typed_regs,
                    bundle.output_slot,
                    TypedRegisterSlot::F32(out),
                    pool,
                );
                return true;
            }
            return false;
        }

        if bundle.operand_slots.len() != 2
            || bundle
                .attrs
                .input_shapes
                .get(1)
                .is_some_and(|s| s.element_type != in_et)
        {
            return false;
        }
        let s0 = bundle.operand_slots[0];
        let s1 = bundle.operand_slots[1];
        if s0 >= typed_regs.len() || s1 >= typed_regs.len() {
            return false;
        }

        if self.try_step_typed_binary_int_or_cmp(bundle, in_et, out_et, typed_regs, pool) {
            return true;
        }
        if in_et != out_et {
            return false;
        }

        match in_et {
            ElementType::F32
                if matches!(
                    bundle.opcode,
                    TpuOpCode::AddF32
                        | TpuOpCode::AddS32
                        | TpuOpCode::SubF32
                        | TpuOpCode::MulF32
                        | TpuOpCode::DivF32
                        | TpuOpCode::Rem
                        | TpuOpCode::Pow
                        | TpuOpCode::Atan2
                        | TpuOpCode::MaxF32
                        | TpuOpCode::MinF32
                ) =>
            {
                if !typed_regs[s0].promote_to_f32_in_place(pool)
                    || !typed_regs[s1].promote_to_f32_in_place(pool)
                {
                    return false;
                }
                let lhs_vals = typed_regs[s0].as_f32_slice();
                let rhs_vals = typed_regs[s1].as_f32_slice();
                if lhs_vals.len() != rhs_vals.len() && lhs_vals.len() != 1 && rhs_vals.len() != 1 {
                    return false;
                }
                let elem_len = lhs_vals.len().max(rhs_vals.len());
                let opcode = bundle.opcode;
                let eval_f32_pair = |lx: f32, ry: f32| -> f32 {
                    match opcode {
                        TpuOpCode::AddF32 | TpuOpCode::AddS32 => lx + ry,
                        TpuOpCode::SubF32 => lx - ry,
                        TpuOpCode::MulF32 => lx * ry,
                        TpuOpCode::DivF32 => lx / ry,
                        TpuOpCode::Rem => xla_tpu_rem_f32(lx, ry),
                        TpuOpCode::Pow => SimulatedTpuHal::eval_cody_waite_pow_f32(lx, ry),
                        TpuOpCode::Atan2 => lx.atan2(ry),
                        TpuOpCode::MaxF32 => lx.max(ry),
                        _ => lx.min(ry),
                    }
                };
                let out = if elem_len >= 262_144 {
                    let mut out = pool.take_zeroed_f32(elem_len);
                    let dst_base = out.as_mut_ptr() as usize;
                    let total = out.len();
                    let fa = lhs_vals.first().copied().unwrap_or(0.0);
                    let fb = rhs_vals.first().copied().unwrap_or(0.0);
                    let same_len = lhs_vals.len() == rhs_vals.len();
                    super::global_gemm_worker_pool().execute_parallel_items(
                        elem_len,
                        65_536,
                        |start, cnt| {
                            let len = cnt.min(total.saturating_sub(start));
                            // SAFETY: Disjoint `[start .. start + len)` slice of `out`.
                            let dst_sub = unsafe {
                                std::slice::from_raw_parts_mut(
                                    (dst_base as *mut f32).add(start),
                                    len,
                                )
                            };
                            if same_len {
                                let l_sub = lhs_vals.get(start..start + len).unwrap_or(&[]);
                                let r_sub = rhs_vals.get(start..start + len).unwrap_or(&[]);
                                for ((slot_mut, &lx), &ry) in
                                    dst_sub.iter_mut().zip(l_sub).zip(r_sub)
                                {
                                    *slot_mut = eval_f32_pair(lx, ry);
                                }
                            } else {
                                for (off, slot_mut) in dst_sub.iter_mut().enumerate() {
                                    let idx = start + off;
                                    let lx = lhs_vals.get(idx).copied().unwrap_or(fa);
                                    let ry = rhs_vals.get(idx).copied().unwrap_or(fb);
                                    *slot_mut = eval_f32_pair(lx, ry);
                                }
                            }
                        },
                    );
                    out
                } else if lhs_vals.len() == rhs_vals.len() {
                    let mut out = pool.take_f32(elem_len);
                    out.extend(
                        lhs_vals
                            .iter()
                            .zip(rhs_vals)
                            .map(|(&lx, &ry)| eval_f32_pair(lx, ry)),
                    );
                    out
                } else {
                    let mut out = pool.take_f32(elem_len);
                    let fa = lhs_vals.first().copied().unwrap_or(0.0);
                    let fb = rhs_vals.first().copied().unwrap_or(0.0);
                    for idx in 0..elem_len {
                        let lhs_el = lhs_vals.get(idx).copied().unwrap_or(fa);
                        let rhs_el = rhs_vals.get(idx).copied().unwrap_or(fb);
                        out.push(eval_f32_pair(lhs_el, rhs_el));
                    }
                    out
                };
                self.pc = bundle.pc_offset;
                self.cycles_executed = self.cycles_executed.saturating_add(1);
                Self::store_typed_slot(
                    typed_regs,
                    bundle.output_slot,
                    TypedRegisterSlot::F32(out),
                    pool,
                );
                true
            }
            ElementType::Bf16
                if matches!(
                    bundle.opcode,
                    TpuOpCode::AddF32 | TpuOpCode::SubF32 | TpuOpCode::MulF32
                ) =>
            {
                typed_regs[s0].ensure_bytes_in_place(pool);
                typed_regs[s1].ensure_bytes_in_place(pool);
                let a = typed_regs[s0].as_bytes_slice();
                let b = typed_regs[s1].as_bytes_slice();
                if a.is_empty() || a.len() != b.len() || (a.len() % 2) != 0 {
                    return false;
                }
                let mut out = pool.take_bytes(a.len());
                for (ca, cb) in a.chunks_exact(2).zip(b.chunks_exact(2)) {
                    let xa = f32::from_bits(u32::from(u16::from_le_bytes([ca[0], ca[1]])) << 16);
                    let yb = f32::from_bits(u32::from(u16::from_le_bytes([cb[0], cb[1]])) << 16);
                    let r = match bundle.opcode {
                        TpuOpCode::AddF32 => xa + yb,
                        TpuOpCode::SubF32 => xa - yb,
                        _ => xa * yb,
                    };
                    out.extend_from_slice(&f32_to_bf16_bits_rne(r).to_le_bytes());
                }
                self.pc = bundle.pc_offset;
                self.cycles_executed = self.cycles_executed.saturating_add(1);
                Self::store_typed_slot(
                    typed_regs,
                    bundle.output_slot,
                    TypedRegisterSlot::Bytes(out),
                    pool,
                );
                true
            }
            ElementType::F64
                if matches!(
                    bundle.opcode,
                    TpuOpCode::AddF32 | TpuOpCode::SubF32 | TpuOpCode::MulF32
                ) =>
            {
                if !typed_regs[s0].promote_to_f64_in_place(pool)
                    || !typed_regs[s1].promote_to_f64_in_place(pool)
                {
                    return false;
                }
                let a = typed_regs[s0].as_f64_slice();
                let b = typed_regs[s1].as_f64_slice();
                if a.len() != b.len() {
                    return false;
                }
                let mut out = pool.take_f64(a.len());
                match bundle.opcode {
                    TpuOpCode::AddF32 => out.extend(a.iter().zip(b).map(|(&x, &y)| x + y)),
                    TpuOpCode::SubF32 => out.extend(a.iter().zip(b).map(|(&x, &y)| x - y)),
                    _ => out.extend(a.iter().zip(b).map(|(&x, &y)| x * y)),
                }
                self.pc = bundle.pc_offset;
                self.cycles_executed = self.cycles_executed.saturating_add(1);
                Self::store_typed_slot(
                    typed_regs,
                    bundle.output_slot,
                    TypedRegisterSlot::F64(out),
                    pool,
                );
                true
            }
            ElementType::S64
                if matches!(
                    bundle.opcode,
                    TpuOpCode::AddF32
                        | TpuOpCode::AddS32
                        | TpuOpCode::SubF32
                        | TpuOpCode::MulF32
                        | TpuOpCode::And
                        | TpuOpCode::Or
                        | TpuOpCode::XorBytes
                ) =>
            {
                if !typed_regs[s0].promote_to_i64_in_place(pool)
                    || !typed_regs[s1].promote_to_i64_in_place(pool)
                {
                    return false;
                }
                let a = typed_regs[s0].as_i64_slice();
                let b = typed_regs[s1].as_i64_slice();
                if a.len() != b.len() {
                    return false;
                }
                let mut out = pool.take_i64(a.len());
                match bundle.opcode {
                    TpuOpCode::AddF32 | TpuOpCode::AddS32 => {
                        out.extend(a.iter().zip(b).map(|(&x, &y)| x.wrapping_add(y)));
                    }
                    TpuOpCode::SubF32 => {
                        out.extend(a.iter().zip(b).map(|(&x, &y)| x.wrapping_sub(y)));
                    }
                    TpuOpCode::MulF32 => {
                        out.extend(a.iter().zip(b).map(|(&x, &y)| x.wrapping_mul(y)));
                    }
                    TpuOpCode::And => out.extend(a.iter().zip(b).map(|(&x, &y)| x & y)),
                    TpuOpCode::Or => out.extend(a.iter().zip(b).map(|(&x, &y)| x | y)),
                    _ => out.extend(a.iter().zip(b).map(|(&x, &y)| x ^ y)),
                }
                self.pc = bundle.pc_offset;
                self.cycles_executed = self.cycles_executed.saturating_add(1);
                Self::store_typed_slot(
                    typed_regs,
                    bundle.output_slot,
                    TypedRegisterSlot::I64(out),
                    pool,
                );
                true
            }
            _ => false,
        }
    }

    /// Executes a `While` loop bundle in-place across [`TypedRegisterSlot`] registers backed by `pool`,
    /// recycling previous iteration buffers into `pool` so small-trip-count (`<= 64`) and bounded
    /// integer/bitwise/float loops run with zero per-iteration heap allocations.
    ///
    /// # Arguments
    ///
    /// * `bundle` - `While` [`TpuInstructionBundle`] carrying condition and body sub-computations.
    /// * `default_elem_type` - Fallback [`ElementType`].
    /// * `typed_regs` - Mutable flat [`TypedRegisterSlot`] register slice.
    /// * `pool` - Thread-local [`ExecutionScratchPool`].
    /// * `last_result` - Mutable fallback output byte buffer.
    fn step_while_bundle_typed(
        &mut self,
        bundle: &TpuInstructionBundle,
        default_elem_type: ElementType,
        typed_regs: &mut [TypedRegisterSlot],
        pool: &mut ExecutionScratchPool,
        last_result: &mut Vec<u8>,
    ) {
        let mut init_slots: smallvec::SmallVec<[TypedRegisterSlot; 16]> =
            smallvec::SmallVec::with_capacity(bundle.attrs.while_state_slots.len());
        for &in_slot in &bundle.operand_slots {
            let cloned = typed_regs
                .get(in_slot)
                .map_or_else(TypedRegisterSlot::default, |r| r.clone_pooled(pool));
            init_slots.push(cloned);
        }
        for (&st_slot, init_val) in bundle.attrs.while_state_slots.iter().zip(init_slots) {
            Self::store_typed_slot(typed_regs, st_slot, init_val, pool);
        }
        let cond_bundles = bundle
            .attrs
            .sub_computations
            .first()
            .map_or(&[][..], Vec::as_slice);
        let body_bundles = bundle
            .attrs
            .sub_computations
            .get(1)
            .map_or(&[][..], Vec::as_slice);
        let body_slots = &bundle.attrs.while_body_slots;
        let state_slots = &bundle.attrs.while_state_slots;
        let can_ping_pong_move = body_slots.iter().enumerate().all(|(idx, &bs)| {
            !state_slots.contains(&bs)
                && body_slots
                    .iter()
                    .enumerate()
                    .all(|(other_idx, &other_bs)| idx == other_idx || bs != other_bs)
        });
        let mut next_vals: smallvec::SmallVec<[TypedRegisterSlot; 16]> =
            smallvec::SmallVec::with_capacity(body_slots.len());
        for _ in 0..super::MAX_WHILE_ITERATIONS {
            self.step_typed_bundle_list(
                cond_bundles,
                default_elem_type,
                typed_regs,
                pool,
                last_result,
            );
            let keep_going = bundle
                .attrs
                .while_cond_slot
                .and_then(|cs| typed_regs.get(cs))
                .is_some_and(TypedRegisterSlot::is_truthy);
            if !keep_going {
                break;
            }
            self.step_typed_bundle_list(
                body_bundles,
                default_elem_type,
                typed_regs,
                pool,
                last_result,
            );
            next_vals.clear();
            if can_ping_pong_move {
                for &bs in body_slots {
                    let moved = typed_regs
                        .get_mut(bs)
                        .map_or_else(TypedRegisterSlot::default, std::mem::take);
                    next_vals.push(moved);
                }
            } else {
                for &bs in body_slots {
                    let cloned = typed_regs
                        .get(bs)
                        .map_or_else(TypedRegisterSlot::default, |r| r.clone_pooled(pool));
                    next_vals.push(cloned);
                }
            }
            for (&st_slot, next_val) in state_slots.iter().zip(next_vals.drain(..)) {
                Self::store_typed_slot(typed_regs, st_slot, next_val, pool);
            }
        }
        if let Some(&last_st) = state_slots.last()
            && let Some(reg) = typed_regs.get(last_st)
        {
            let prev = std::mem::replace(last_result, reg.to_le_bytes_pooled(pool));
            pool.recycle_bytes(prev);
        }
    }

    /// Executes a `Conditional` branch bundle in-place across [`TypedRegisterSlot`] registers backed by `pool`
    /// with `O(1)` scalar branch selector indexing and stack-inline `SmallVec` result marshaling.
    ///
    /// # Arguments
    ///
    /// * `bundle` - `Conditional` [`TpuInstructionBundle`] carrying branch sub-computations.
    /// * `default_elem_type` - Fallback [`ElementType`].
    /// * `typed_regs` - Mutable flat [`TypedRegisterSlot`] register slice.
    /// * `pool` - Thread-local [`ExecutionScratchPool`].
    /// * `last_result` - Mutable fallback output byte buffer.
    fn step_conditional_bundle_typed(
        &mut self,
        bundle: &TpuInstructionBundle,
        default_elem_type: ElementType,
        typed_regs: &mut [TypedRegisterSlot],
        pool: &mut ExecutionScratchPool,
        last_result: &mut Vec<u8>,
    ) {
        let num_br = bundle.attrs.sub_computations.len();
        let branch_idx = if bundle.attrs.conditional_is_indexed {
            let sel_ty = bundle
                .attrs
                .input_shapes
                .first()
                .map_or(ElementType::S32, |s| s.element_type);
            let raw_i = bundle
                .operand_slots
                .first()
                .and_then(|&s| typed_regs.get(s))
                .map_or(0_i64, |r| r.first_i64_scalar(sel_ty));
            if raw_i < 0 {
                num_br.saturating_sub(1)
            } else {
                let max_br = num_br.saturating_sub(1);
                usize::try_from(raw_i).unwrap_or(max_br).min(max_br)
            }
        } else if bundle
            .operand_slots
            .first()
            .and_then(|&s| typed_regs.get(s))
            .is_some_and(TypedRegisterSlot::is_truthy)
        {
            0
        } else {
            1.min(num_br.saturating_sub(1))
        };
        let chosen = bundle
            .attrs
            .sub_computations
            .get(branch_idx)
            .map_or(&[][..], Vec::as_slice);
        self.step_typed_bundle_list(chosen, default_elem_type, typed_regs, pool, last_result);
        if let Some(br_outs) = bundle.attrs.branch_output_slots.get(branch_idx) {
            let mut vals: smallvec::SmallVec<[TypedRegisterSlot; 16]> =
                smallvec::SmallVec::with_capacity(br_outs.len());
            for &s in br_outs {
                vals.push(
                    typed_regs
                        .get(s)
                        .map_or_else(TypedRegisterSlot::default, |r| r.clone_pooled(pool)),
                );
            }
            for (&dst_s, val) in bundle.attrs.conditional_result_slots.iter().zip(vals) {
                Self::store_typed_slot(typed_regs, dst_s, val, pool);
            }
        }
    }

    /// Marks every register slot referenced inside nested `sub_computations` as `usize::MAX`
    /// in `last_use` so nested control-flow operands are never prematurely recycled.
    ///
    /// # Arguments
    ///
    /// * `bundle` - Parent [`TpuInstructionBundle`] whose nested regions are scanned.
    /// * `last_use` - Per-slot last-use bundle index vector (`usize::MAX` = pinned live).
    fn pin_nested_control_flow_slots(bundle: &TpuInstructionBundle, last_use: &mut [usize]) {
        for &s in bundle
            .attrs
            .while_state_slots
            .iter()
            .chain(bundle.attrs.while_body_slots.iter())
            .chain(bundle.attrs.conditional_result_slots.iter())
        {
            if let Some(cell) = last_use.get_mut(s) {
                *cell = usize::MAX;
            }
        }
        if let Some(cs) = bundle.attrs.while_cond_slot
            && let Some(cell) = last_use.get_mut(cs)
        {
            *cell = usize::MAX;
        }
        for br in &bundle.attrs.branch_output_slots {
            for &s in br {
                if let Some(cell) = last_use.get_mut(s) {
                    *cell = usize::MAX;
                }
            }
        }
        for sub in &bundle.attrs.sub_computations {
            for sb in sub {
                for &op_s in &sb.operand_slots {
                    if let Some(cell) = last_use.get_mut(op_s) {
                        *cell = usize::MAX;
                    }
                }
                if let Some(cell) = last_use.get_mut(sb.output_slot) {
                    *cell = usize::MAX;
                }
                Self::pin_nested_control_flow_slots(sb, last_use);
            }
        }
    }

    /// Computes per-slot last-use top-level bundle indices (`usize::MAX` for live-out `output_slots`,
    /// multiply-defined slots, or slots accessed inside nested `While`/`Conditional` regions) so dead
    /// intermediate activations and superseded weight buffers recycle into [`ExecutionScratchPool`]
    /// immediately across unrolled multi-step training graphs.
    ///
    /// # Arguments
    ///
    /// * `bundles` - Top-level lowered [`TpuInstructionBundle`] sequence.
    /// * `output_slots` - Live-out program result slots.
    /// * `total_slots` - Total register slot count.
    pub(crate) fn compute_top_level_slot_last_uses(
        bundles: &[TpuInstructionBundle],
        output_slots: &[usize],
        total_slots: usize,
    ) -> Vec<usize> {
        let mut last_use = vec![0_usize; total_slots];
        let mut def_counts = vec![0_u16; total_slots];
        for (b_idx, b) in bundles.iter().enumerate() {
            for off in 0..=b.attrs.extra_output_shapes.len() {
                if let Some(dc) = def_counts.get_mut(b.output_slot + off) {
                    *dc = dc.saturating_add(1);
                }
            }
            for &op_s in &b.operand_slots {
                if let Some(lu) = last_use.get_mut(op_s)
                    && *lu != usize::MAX
                {
                    *lu = (*lu).max(b_idx);
                }
            }
            if !b.attrs.sub_computations.is_empty() {
                Self::pin_nested_control_flow_slots(b, &mut last_use);
            }
        }
        for (lu, &dc) in last_use.iter_mut().zip(&def_counts) {
            if dc > 1 {
                *lu = usize::MAX;
            }
        }
        for &out_s in output_slots {
            if let Some(lu) = last_use.get_mut(out_s) {
                *lu = usize::MAX;
            }
        }
        last_use
    }

    /// Evaluates a slice of [`TpuInstructionBundle`]s across `typed_regs` backed by `pool`,
    /// supporting nested `While` and `Conditional` structured control flow in-place.
    ///
    /// # Arguments
    ///
    /// * `bundles` - Slice of lowered [`TpuInstructionBundle`]s to step sequentially.
    /// * `default_elem_type` - Fallback [`ElementType`].
    /// * `typed_regs` - Mutable [`TypedRegisterSlot`] register file.
    /// * `pool` - Thread-local [`ExecutionScratchPool`].
    /// * `last_result` - Mutable fallback output byte buffer.
    fn step_typed_bundle_list(
        &mut self,
        bundles: &[TpuInstructionBundle],
        default_elem_type: ElementType,
        typed_regs: &mut [TypedRegisterSlot],
        pool: &mut ExecutionScratchPool,
        last_result: &mut Vec<u8>,
    ) {
        self.step_typed_bundle_list_with_liveness(
            bundles,
            default_elem_type,
            typed_regs,
            pool,
            last_result,
            None,
        );
    }

    /// Evaluates a slice of [`TpuInstructionBundle`]s across `typed_regs` backed by `pool`,
    /// immediately recycling dead SSA [`TypedRegisterSlot`] buffers into `pool` when `slot_liveness`
    /// indicates a slot's final consumer has retired.
    ///
    /// # Arguments
    ///
    /// * `bundles` - Slice of lowered [`TpuInstructionBundle`]s to step sequentially.
    /// * `default_elem_type` - Fallback [`ElementType`].
    /// * `typed_regs` - Mutable [`TypedRegisterSlot`] register file.
    /// * `pool` - Thread-local [`ExecutionScratchPool`].
    /// * `last_result` - Mutable fallback output byte buffer.
    /// * `slot_liveness` - Optional `(base_bundle_index, slot_last_uses)` liveness descriptor.
    #[allow(clippy::indexing_slicing, clippy::too_many_lines)]
    fn step_typed_bundle_list_with_liveness(
        &mut self,
        bundles: &[TpuInstructionBundle],
        default_elem_type: ElementType,
        typed_regs: &mut [TypedRegisterSlot],
        pool: &mut ExecutionScratchPool,
        last_result: &mut Vec<u8>,
        slot_liveness: Option<(usize, &[usize])>,
    ) {
        let (base_b_idx, slot_last_uses) = match slot_liveness {
            Some((base, lu)) => (base, Some(lu)),
            None => (0_usize, None),
        };
        for (b_idx, bundle) in bundles.iter().enumerate() {
            let global_b_idx = base_b_idx + b_idx;
            if bundle.opcode == crate::compiler::TpuOpCode::While
                && !bundle.attrs.while_state_slots.is_empty()
                && bundle.attrs.sub_computations.len() >= 2
            {
                self.step_while_bundle_typed(
                    bundle,
                    default_elem_type,
                    typed_regs,
                    pool,
                    last_result,
                );
                continue;
            }
            if bundle.opcode == crate::compiler::TpuOpCode::Conditional
                && !bundle.attrs.conditional_result_slots.is_empty()
                && !bundle.attrs.sub_computations.is_empty()
            {
                self.step_conditional_bundle_typed(
                    bundle,
                    default_elem_type,
                    typed_regs,
                    pool,
                    last_result,
                );
                continue;
            }
            let pt_src = bundle.operand_slots.first().copied().unwrap_or(usize::MAX);
            let is_typed_passthrough = bundle.attrs.extra_output_shapes.is_empty()
                && bundle.attrs.fused_dag.is_none()
                && bundle.operand_slots.len() == 1
                && pt_src < typed_regs.len()
                && bundle.output_slot < typed_regs.len()
                && (matches!(
                    bundle.opcode,
                    crate::compiler::TpuOpCode::Reshape
                        | crate::compiler::TpuOpCode::Identity
                        | crate::compiler::TpuOpCode::OutboundDma
                        | crate::compiler::TpuOpCode::WaitDma
                ) || (bundle.opcode == crate::compiler::TpuOpCode::CustomCall
                    && matches!(
                        bundle.attrs.custom_call_target.as_str(),
                        "Sharding"
                            | "SPMDFullToShardShape"
                            | "SPMDShardToFullShape"
                            | "xla.sdy.GlobalToLocalShape"
                            | "xla.sdy.LocalToGlobalShape"
                    )))
                && (matches!(
                    bundle.attrs.custom_call_target.as_str(),
                    "SPMDFullToShardShape"
                        | "SPMDShardToFullShape"
                        | "xla.sdy.GlobalToLocalShape"
                        | "xla.sdy.LocalToGlobalShape"
                ) || bundle
                    .attrs
                    .input_shapes
                    .first()
                    .zip(bundle.attrs.output_shape.as_ref())
                    .is_none_or(|(i_sh, o_sh)| {
                        i_sh.element_type == o_sh.element_type
                            && i_sh.unpadded_byte_size() == o_sh.unpadded_byte_size()
                    }));
            if is_typed_passthrough {
                self.pc = bundle.pc_offset;
                self.cycles_executed = self.cycles_executed.saturating_add(1);
                if pt_src != bundle.output_slot {
                    let can_move =
                        slot_last_uses.and_then(|lu| lu.get(pt_src)).copied() == Some(global_b_idx);
                    let next_slot = if can_move {
                        std::mem::take(&mut typed_regs[pt_src])
                    } else {
                        typed_regs[pt_src].clone_pooled(pool)
                    };
                    Self::store_typed_slot(typed_regs, bundle.output_slot, next_slot, pool);
                }
                continue;
            }
            if !self.try_step_typed_bundle(bundle, default_elem_type, typed_regs, pool) {
                let mut op_slices: Vec<&[u8]> = Vec::with_capacity(bundle.operand_slots.len());
                for &slot in &bundle.operand_slots {
                    let slice = typed_regs
                        .get(slot)
                        .map_or(&[][..], TypedRegisterSlot::as_le_bytes_slice);
                    op_slices.push(slice);
                }
                if bundle.attrs.extra_output_shapes.is_empty() {
                    let evaluated = if bundle.attrs.sub_computations.is_empty() {
                        let bundle_et = bundle
                            .attrs
                            .output_shape
                            .as_ref()
                            .map_or(default_elem_type, |s| s.element_type);
                        self.pc = bundle.pc_offset;
                        self.cycles_executed = self.cycles_executed.saturating_add(1);
                        SimulatedTpuHal::eval_bundle_with_attrs(bundle, bundle_et, &op_slices)
                    } else {
                        self.step_bundle_with_attrs(bundle, default_elem_type, &op_slices)
                    };
                    if bundle.output_slot < typed_regs.len() {
                        Self::store_typed_slot(
                            typed_regs,
                            bundle.output_slot,
                            TypedRegisterSlot::Bytes(evaluated),
                            pool,
                        );
                    } else {
                        let prev = std::mem::replace(last_result, evaluated);
                        pool.recycle_bytes(prev);
                    }
                } else {
                    let multi_outs = SimulatedTpuHal::eval_multi_output_bundle_with_attrs(
                        bundle,
                        default_elem_type,
                        &op_slices,
                    );
                    for (offset, val) in multi_outs.into_iter().enumerate() {
                        last_result.clone_from(&val);
                        Self::store_typed_slot(
                            typed_regs,
                            bundle.output_slot + offset,
                            TypedRegisterSlot::Bytes(val),
                            pool,
                        );
                    }
                }
            }

            if let Some(last_uses) = slot_last_uses {
                let extra_end = bundle.output_slot + bundle.attrs.extra_output_shapes.len();
                for &op_slot in &bundle.operand_slots {
                    if (op_slot < bundle.output_slot || op_slot > extra_end)
                        && last_uses.get(op_slot) == Some(&global_b_idx)
                        && let Some(dead_reg) = typed_regs.get_mut(op_slot)
                    {
                        let dead = std::mem::take(dead_reg);
                        pool.recycle_slot(dead);
                    }
                }
            }
        }
    }

    /// Executes a [`CompiledProgram`] across pre-staged [`TypedRegisterSlot`] inputs and returns
    /// `output_count` output buffers, reusing thread-local [`ExecutionScratchPool`] buffers.
    ///
    /// # Arguments
    ///
    /// * `program` - Lowered [`CompiledProgram`] to execute.
    /// * `typed_inputs` - Pre-staged [`TypedRegisterSlot`] parameter slots (`0..inputs.len()`).
    /// * `output_count` - Number of output tensor buffers requested by the caller.
    #[allow(clippy::indexing_slicing, clippy::too_many_lines)]
    pub fn execute_compiled_program_typed_slots(
        &mut self,
        program: &CompiledProgram,
        typed_inputs: Vec<TypedRegisterSlot>,
        output_count: usize,
    ) -> Vec<Vec<u8>> {
        let default_elem_type = program
            .output_shapes
            .first()
            .map_or(ElementType::F32, |s| s.element_type);
        let needs_fallback = output_count > program.output_slots.len();
        let liveness_plan =
            Self::resolve_typed_liveness_plan(program, typed_inputs.len(), output_count);
        let (total_slots, ref slot_last_uses) = *liveness_plan;

        ExecutionScratchPool::with_thread_local(|pool| {
            let mut typed_regs = typed_inputs;
            for (in_slot, slot_val) in typed_regs.iter().enumerate() {
                let word0 = Self::read_typed_reg_u32_word(slot_val, 0);
                self.vreg_words[in_slot & 63] = word0;
                self.vmem_words[in_slot & 255] = word0;
            }
            typed_regs.resize_with(total_slots, TypedRegisterSlot::default);
            let mut last_result = Vec::new();

            self.step_typed_bundle_list_with_liveness(
                &program.instruction_bundles,
                default_elem_type,
                &mut typed_regs,
                pool,
                &mut last_result,
                Some((0, slot_last_uses)),
            );

            if needs_fallback && last_result.is_empty() {
                let fallback_slot = program
                    .instruction_bundles
                    .last()
                    .map_or(0, |b| b.output_slot);
                last_result = typed_regs
                    .get(fallback_slot)
                    .map_or_else(Vec::new, |reg_val| reg_val.to_le_bytes_pooled(pool));
            }

            let mut outputs = Vec::with_capacity(output_count);
            for out_idx in 0..output_count {
                if let Some((&slot, reg)) = program
                    .output_slots
                    .get(out_idx)
                    .and_then(|s| typed_regs.get_mut(*s).map(|r| (s, r)))
                {
                    let remaining = program.output_slots.get(out_idx + 1..).unwrap_or(&[]);
                    if out_idx + 1 == output_count || !remaining.contains(&slot) {
                        let taken = std::mem::take(reg);
                        outputs.push(taken.into_le_bytes_vec(pool));
                    } else {
                        outputs.push(reg.to_le_bytes_pooled(pool));
                    }
                } else {
                    outputs.push(last_result.clone());
                }
            }
            pool.recycle_bytes(last_result);
            for rem in typed_regs {
                pool.recycle_slot(rem);
            }
            outputs
        })
    }

    /// Resolves `(total_slots, slot_last_uses)` for [`Self::execute_compiled_program_typed_slots`],
    /// memoizing liveness vectors in a 16-slot thread-local cache for sealed programs.
    ///
    /// # Arguments
    ///
    /// * `program` - Executed [`CompiledProgram`].
    /// * `num_inputs` - Count of staged input [`TypedRegisterSlot`]s.
    /// * `output_count` - Number of output buffers requested by the caller.
    fn resolve_typed_liveness_plan(
        program: &CompiledProgram,
        num_inputs: usize,
        output_count: usize,
    ) -> std::rc::Rc<(usize, Vec<usize>)> {
        /// Cached `(total_slots, slot_last_uses)` liveness vector pair.
        type LivenessPlan = (usize, Vec<usize>);
        /// Cache key `(sealed_hash64, bundle_count, num_inputs, output_count)`.
        type LivenessKey = (u64, usize, usize, usize);
        /// Single direct-mapped TLS cache slot entry.
        type LivenessCacheSlot = Option<(LivenessKey, std::rc::Rc<LivenessPlan>)>;
        thread_local! {
            /// Direct-mapped 16-slot thread-local liveness cache for sealed typed-register programs.
            static TYPED_LIVENESS_TLS: RefCell<[LivenessCacheSlot; 16]> =
                const { RefCell::new([const { None }; 16]) };
        }
        let build = || -> LivenessPlan {
            let max_slot = Self::max_slot_in_bundles(&program.instruction_bundles)
                .max(program.output_slots.iter().copied().max().unwrap_or(0));
            let total_slots = (max_slot + 1).max(num_inputs);
            let mut slot_last_uses = Self::compute_top_level_slot_last_uses(
                &program.instruction_bundles,
                &program.output_slots,
                total_slots,
            );
            if output_count > program.output_slots.len() {
                slot_last_uses
                    .iter_mut()
                    .take(1)
                    .for_each(|cell0| *cell0 = usize::MAX);
                if let Some(cell_last) = program
                    .instruction_bundles
                    .last()
                    .and_then(|last_b| slot_last_uses.get_mut(last_b.output_slot))
                {
                    *cell_last = usize::MAX;
                }
            }
            (total_slots, slot_last_uses)
        };
        let hash = program.sealed_resident_hash64;
        if hash == 0 {
            return std::rc::Rc::new(build());
        }
        let key: LivenessKey = (
            hash,
            program.instruction_bundles.len(),
            num_inputs,
            output_count,
        );
        let slot_idx = usize::try_from(hash & 15).unwrap_or(0);
        TYPED_LIVENESS_TLS.with(|cell| {
            if let Some(Some((cached_key, cached_rc))) = cell.borrow().get(slot_idx)
                && *cached_key == key
            {
                return std::rc::Rc::clone(cached_rc);
            }
            let plan_rc = std::rc::Rc::new(build());
            for slot in cell.borrow_mut().iter_mut().skip(slot_idx).take(1) {
                *slot = Some((key, std::rc::Rc::clone(&plan_rc)));
            }
            plan_rc
        })
    }

    /// Checks whether `program` can execute zero-copy over borrowed `&[u8]` parameter slices via
    /// [`Self::execute_compiled_program_borrowed_slices`] without cloning multi-gigabyte inputs.
    ///
    /// # Arguments
    ///
    /// * `program` - Candidate [`CompiledProgram`].
    #[must_use]
    #[allow(clippy::too_many_lines)]
    pub fn can_execute_program_with_borrowed_slices(program: &CompiledProgram) -> bool {
        use crate::compiler::TpuOpCode;
        if program.instruction_bundles.is_empty()
            || program.instruction_bundles.iter().any(|b| {
                !b.attrs.extra_output_shapes.is_empty()
                    || (!b.attrs.sub_computations.is_empty()
                        && !matches!(
                            b.opcode,
                            TpuOpCode::AllReduceSumF32
                                | TpuOpCode::ReduceScatter
                                | TpuOpCode::ReduceSumF32
                                | TpuOpCode::ReduceMax
                                | TpuOpCode::ReduceMin
                                | TpuOpCode::Scatter
                                | TpuOpCode::SelectAndScatter
                        ))
                    || matches!(
                        b.opcode,
                        TpuOpCode::While
                            | TpuOpCode::Conditional
                            | TpuOpCode::Send
                            | TpuOpCode::Recv
                            | TpuOpCode::Sort
                            | TpuOpCode::TopK
                            | TpuOpCode::RngBitGenerator
                    )
            })
        {
            return false;
        }
        if program.instruction_bundles.iter().any(|b| {
            matches!(
                b.opcode,
                TpuOpCode::SparseCoreEmbeddingUpdateFused
                    | TpuOpCode::SlicedDiagonalDot
                    | TpuOpCode::FlashAttentionFused
            )
        }) {
            return true;
        }
        let default_et = program
            .output_shapes
            .first()
            .map_or(ElementType::F32, |s| s.element_type);
        program.instruction_bundles.iter().all(|b| {
            if b.attrs.reduce_dims.is_empty()
                && b.attrs
                    .output_shape
                    .as_ref()
                    .is_some_and(|s| s.element_count() <= 16)
            {
                return true;
            }
            let out_et = b
                .attrs
                .output_shape
                .as_ref()
                .map_or(default_et, |s| s.element_type);
            match b.opcode {
                TpuOpCode::Reshape
                | TpuOpCode::Identity
                | TpuOpCode::OutboundDma
                | TpuOpCode::WaitDma
                | TpuOpCode::FusedElementwise
                | TpuOpCode::Threefry2x32Fused
                | TpuOpCode::BitcastConvert
                | TpuOpCode::Constant
                | TpuOpCode::BroadcastInDim
                | TpuOpCode::AddF32
                | TpuOpCode::AddS32
                | TpuOpCode::SubF32
                | TpuOpCode::MulF32
                | TpuOpCode::DivF32
                | TpuOpCode::Rem
                | TpuOpCode::MaxF32
                | TpuOpCode::MinF32
                | TpuOpCode::And
                | TpuOpCode::Or
                | TpuOpCode::XorBytes
                | TpuOpCode::CompareEq
                | TpuOpCode::CompareLt
                | TpuOpCode::CompareGt
                | TpuOpCode::Select
                | TpuOpCode::Clamp
                | TpuOpCode::TanhF32
                | TpuOpCode::ExpF32
                | TpuOpCode::Log
                | TpuOpCode::Sine
                | TpuOpCode::Cosine
                | TpuOpCode::Sqrt
                | TpuOpCode::Rsqrt
                | TpuOpCode::Abs
                | TpuOpCode::NegF32
                | TpuOpCode::Logistic
                | TpuOpCode::Erf
                | TpuOpCode::ReduceSumF32
                | TpuOpCode::ReduceMax
                | TpuOpCode::ReduceMin => true,
                TpuOpCode::Iota => {
                    matches!(
                        out_et,
                        ElementType::F32 | ElementType::S32 | ElementType::U32
                    )
                }
                TpuOpCode::DotGeneralF32 => {
                    let in_et = b
                        .attrs
                        .input_shapes
                        .first()
                        .map_or(out_et, |s| s.element_type);
                    let dag_ok = b.attrs.fused_dag.as_ref().is_none_or(|d| {
                        out_et == ElementType::F32
                            && d.kind == crate::types::FusionKind::OutputDotEpilogue
                            && !d.ops.is_empty()
                    });
                    dag_ok
                        && b.attrs.ironwood_mx_dot.is_none()
                        && matches!(
                            (in_et, out_et),
                            (
                                ElementType::F32
                                    | ElementType::Bf16
                                    | ElementType::F16
                                    | ElementType::F8E4M3Fn
                                    | ElementType::F8E5M2
                                    | ElementType::S8,
                                ElementType::F32 | ElementType::Bf16
                            )
                        )
                }
                TpuOpCode::Convert => {
                    let in_et = b
                        .attrs
                        .input_shapes
                        .first()
                        .map_or(out_et, |s| s.element_type);
                    matches!(
                        (in_et, out_et),
                        (
                            ElementType::F32
                                | ElementType::Bf16
                                | ElementType::F8E4M3Fn
                                | ElementType::F8E5M2,
                            ElementType::F32 | ElementType::Bf16 | ElementType::F8E4M3Fn
                        ) | (ElementType::S32 | ElementType::U32, ElementType::F32)
                    )
                }
                TpuOpCode::Slice | TpuOpCode::Transpose => (out_et.bit_size() % 8) == 0,
                TpuOpCode::CustomCall => matches!(
                    b.attrs.custom_call_target.as_str(),
                    "Sharding"
                        | "SPMDFullToShardShape"
                        | "SPMDShardToFullShape"
                        | "xla.sdy.GlobalToLocalShape"
                        | "xla.sdy.LocalToGlobalShape"
                ),
                _ => false,
            }
        })
    }

    /// Returns `true` when zero-copy borrowed-slice execution should be preferred over the pooled
    /// [`TypedRegisterSlot`] SIMD VM — specifically when `program` contains a fused huge-slab op
    /// (`SparseCoreEmbeddingUpdateFused`, `SlicedDiagonalDot`, `FlashAttentionFused`) or borrows at
    /// least one `>= 64 KiB` parameter (`max_input_bytes >= 65_536`).
    ///
    /// # Arguments
    ///
    /// * `program` - Candidate [`CompiledProgram`].
    /// * `max_input_bytes` - Largest parameter byte extent for the current invocation.
    #[must_use]
    pub fn prefers_borrowed_slice_execution(
        program: &CompiledProgram,
        max_input_bytes: usize,
    ) -> bool {
        let has_slab_or_fused_op = max_input_bytes >= 65_536
            || program.instruction_bundles.iter().any(|b| {
                matches!(
                    b.opcode,
                    crate::compiler::TpuOpCode::SparseCoreEmbeddingUpdateFused
                        | crate::compiler::TpuOpCode::SlicedDiagonalDot
                        | crate::compiler::TpuOpCode::FlashAttentionFused
                )
            });
        has_slab_or_fused_op && Self::can_execute_program_with_borrowed_slices(program)
    }

    /// Executes a [`CompiledProgram`] directly over borrowed input byte slices (`input_slices`),
    /// avoiding multi-megabyte / multi-gigabyte input buffer copies for `SlicedDiagonalDot` and
    /// `SparseCoreEmbeddingUpdateFused` workloads while validating embedding scatter bounds.
    ///
    /// # Arguments
    ///
    /// * `program` - Lowered [`CompiledProgram`] to evaluate.
    /// * `input_slices` - Borrowed `&[u8]` slices referencing parameter storage in HBM.
    /// * `output_count` - Number of output buffers expected by the caller.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::EmbeddingScatterBoundsError`] if any `SparseCoreEmbeddingUpdateFused`
    /// instruction encounters an out-of-bounds row or probe index.
    #[allow(clippy::too_many_lines)]
    pub fn execute_compiled_program_borrowed_slices(
        &mut self,
        program: &CompiledProgram,
        input_slices: &[&[u8]],
        output_count: usize,
    ) -> LibTpuResult<Vec<Vec<u8>>> {
        let (outs, _) = self.execute_compiled_program_borrowed_slices_with_donations(
            program,
            input_slices,
            output_count,
            &[],
        )?;
        Ok(outs)
    }

    /// Executes `program` over borrowed `input_slices` while deferring un-elided donated
    /// [`crate::compiler::TpuOpCode::SparseCoreEmbeddingUpdateFused`] full-table mutations into
    /// [`PendingInPlaceSparseCoreMutation`] descriptors so `64 MiB+` HBM slabs update in-place with
    /// **zero** full-table clones.
    ///
    /// # Arguments
    ///
    /// * `program` - Lowered [`CompiledProgram`] to evaluate.
    /// * `input_slices` - Borrowed `&[u8]` slices referencing parameter storage in HBM.
    /// * `output_count` - Number of output buffers expected by the caller.
    /// * `donated_param_to_out` - Per-parameter mapping `donated_param_to_out[p_idx] == Some(out_idx)`
    ///   indicating `inputs[p_idx]` shares its HBM address/length 1:1 with donated `outputs[out_idx]`.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::EmbeddingScatterBoundsError`] if any `SparseCoreEmbeddingUpdateFused`
    /// instruction encounters an out-of-bounds row or probe index.
    #[allow(clippy::too_many_lines)]
    pub fn execute_compiled_program_borrowed_slices_with_donations(
        &mut self,
        program: &CompiledProgram,
        input_slices: &[&[u8]],
        output_count: usize,
        donated_param_to_out: &[Option<usize>],
    ) -> LibTpuResult<(Vec<Vec<u8>>, Vec<PendingInPlaceSparseCoreMutation>)> {
        let default_et = program
            .output_shapes
            .first()
            .map_or(ElementType::F32, |s| s.element_type);
        let max_slot = Self::max_slot_in_bundles(&program.instruction_bundles)
            .max(program.output_slots.iter().copied().max().unwrap_or(0));
        let reg_len = (max_slot + 2).max(input_slices.len());
        let mut held_stationary_slices: smallvec::SmallVec<
            [std::rc::Rc<RegisteredStationarySlice>; 4],
        > = smallvec::SmallVec::new();
        let mut reg_borrowed: Vec<std::borrow::Cow<'_, [u8]>> = Vec::with_capacity(reg_len);
        for &sl in input_slices {
            reg_borrowed.push(std::borrow::Cow::Borrowed(sl));
        }
        reg_borrowed.resize_with(reg_len, || std::borrow::Cow::Borrowed(&[][..]));

        let mut pending_in_place: Vec<PendingInPlaceSparseCoreMutation> = Vec::new();
        let mut in_place_out_mask = vec![false; output_count];
        let mut last_slot: Option<usize> = None;
        let plan_rc = Self::resolve_borrowed_exec_plan(program, input_slices.len(), reg_len);
        let (elide_splat_bcast, last_use_b_idx, deferred_b_mask, probed_step_plans) = &*plan_rc;

        for (b_idx, bundle) in program.instruction_bundles.iter().enumerate() {
            if deferred_b_mask.get(b_idx).copied().unwrap_or(false) {
                continue;
            }
            let is_zero_copy_passthrough = matches!(
                bundle.opcode,
                crate::compiler::TpuOpCode::Reshape
                    | crate::compiler::TpuOpCode::Identity
                    | crate::compiler::TpuOpCode::OutboundDma
                    | crate::compiler::TpuOpCode::WaitDma
                    | crate::compiler::TpuOpCode::BitcastConvert
            ) || (bundle.opcode
                == crate::compiler::TpuOpCode::BroadcastInDim
                && bundle
                    .attrs
                    .broadcast_dims
                    .windows(2)
                    .all(|w| w.first() < w.get(1))
                && bundle
                    .attrs
                    .input_shapes
                    .first()
                    .zip(bundle.attrs.output_shape.as_ref())
                    .is_some_and(|(i_sh, o_sh)| {
                        i_sh.element_type == o_sh.element_type
                            && i_sh.element_count() == o_sh.element_count()
                    }))
                || (bundle.opcode == crate::compiler::TpuOpCode::CustomCall
                    && matches!(
                        bundle.attrs.custom_call_target.as_str(),
                        "Sharding"
                            | "SPMDFullToShardShape"
                            | "SPMDShardToFullShape"
                            | "xla.sdy.GlobalToLocalShape"
                            | "xla.sdy.LocalToGlobalShape"
                    ));

            if is_zero_copy_passthrough
                && let [src_slot] = bundle.operand_slots.as_slice()
                && bundle.attrs.output_shape.as_ref().is_none_or(|s| {
                    let src_len = reg_borrowed.get(*src_slot).map_or(0, |c| c.len());
                    s.unpadded_byte_size().0 == src_len
                })
            {
                let can_move_owned = bundle.output_slot == *src_slot
                    || last_use_b_idx.get(*src_slot).copied() == Some(b_idx);
                let fast_cow = match reg_borrowed.get(*src_slot) {
                    Some(std::borrow::Cow::Borrowed(src_sl)) => {
                        Some(std::borrow::Cow::Borrowed(*src_sl))
                    }
                    Some(std::borrow::Cow::Owned(_)) if can_move_owned => reg_borrowed
                        .get_mut(*src_slot)
                        .map(|cell| std::mem::replace(cell, std::borrow::Cow::Borrowed(&[][..]))),
                    _ => None,
                };
                if let Some(moved_cow) = fast_cow {
                    self.pc = bundle.pc_offset;
                    self.cycles_executed = self.cycles_executed.saturating_add(1);
                    let mut out_opt = Some(moved_cow);
                    for dst in reg_borrowed.iter_mut().skip(bundle.output_slot).take(1) {
                        *dst = out_opt.take().unwrap_or_default();
                        last_slot = Some(bundle.output_slot);
                    }
                    continue;
                }
            }

            if bundle.opcode == crate::compiler::TpuOpCode::Slice
                && let Some(&src_slot) = bundle.operand_slots.first()
                && let Some(std::borrow::Cow::Borrowed(src_sl)) = reg_borrowed.get(src_slot)
            {
                let src_borrowed = *src_sl;
                if let Some(sub_sl) =
                    Self::try_contiguous_leading_slice(src_borrowed, &bundle.attrs)
                {
                    self.pc = bundle.pc_offset;
                    self.cycles_executed = self.cycles_executed.saturating_add(1);
                    for dst in reg_borrowed.iter_mut().skip(bundle.output_slot).take(1) {
                        *dst = std::borrow::Cow::Borrowed(sub_sl);
                        last_slot = Some(bundle.output_slot);
                    }
                    continue;
                }
                let out_bytes = bundle
                    .attrs
                    .output_shape
                    .as_ref()
                    .map_or(usize::MAX, |s| s.unpadded_byte_size().0);
                if program.sealed_resident_hash64 != 0
                    && out_bytes <= MAX_MEMOIZED_STATIONARY_SLICE_BYTES
                    && let Some(src_tok) =
                        super::emulator::core_engine::lookup_immutable_hbm_slab_token(src_borrowed)
                {
                    let bundle_et = bundle
                        .attrs
                        .output_shape
                        .as_ref()
                        .map_or(default_et, |s| s.element_type);
                    let memo_rc = Self::resolve_stationary_borrowed_slice(
                        program.sealed_resident_hash64,
                        src_tok,
                        b_idx,
                        bundle,
                        bundle_et,
                        src_borrowed,
                    );
                    let ptr_len = (memo_rc.as_slice().as_ptr(), memo_rc.as_slice().len());
                    held_stationary_slices.push(memo_rc);
                    // SAFETY: `memo_rc` is retained inside `held_stationary_slices`, which is
                    // declared before `reg_borrowed` and never mutated in place (`Rc<Vec<u8>>` heap
                    // storage does not move when `SmallVec` grows), so `(ptr, len)` outlives `reg_borrowed`.
                    let memo_sl = unsafe { std::slice::from_raw_parts(ptr_len.0, ptr_len.1) };
                    self.pc = bundle.pc_offset;
                    self.cycles_executed = self.cycles_executed.saturating_add(1);
                    for dst in reg_borrowed.iter_mut().skip(bundle.output_slot).take(1) {
                        *dst = std::borrow::Cow::Borrowed(memo_sl);
                        last_slot = Some(bundle.output_slot);
                    }
                    continue;
                }
            }

            let mut op_refs: smallvec::SmallVec<[&[u8]; 8]> =
                smallvec::SmallVec::with_capacity(bundle.operand_slots.len());
            for &op_slot in &bundle.operand_slots {
                let slice_ref: &[u8] = reg_borrowed.get(op_slot).map_or(&[], |c| c.as_ref());
                op_refs.push(slice_ref);
            }
            let out_cow: std::borrow::Cow<'_, [u8]> = if elide_splat_bcast
                .get(b_idx)
                .copied()
                .unwrap_or(false)
            {
                let src_slot = bundle.operand_slots.first().copied().unwrap_or(0);
                std::borrow::Cow::Owned(
                    reg_borrowed
                        .get(src_slot)
                        .map_or_else(Vec::new, |c| c.as_ref().to_vec()),
                )
            } else if bundle.opcode == crate::compiler::TpuOpCode::SparseCoreEmbeddingUpdateFused
                && let Some(ref sc_attr) = bundle.attrs.sparsecore_embedding_update
            {
                let in_et = bundle
                    .attrs
                    .input_shapes
                    .first()
                    .or(bundle.attrs.output_shape.as_ref())
                    .map_or(default_et, |s| s.element_type);
                let idx_et = bundle
                    .attrs
                    .input_shapes
                    .get(1)
                    .map_or(ElementType::S32, |s| s.element_type);
                let probe_et = bundle
                    .attrs
                    .input_shapes
                    .get(3)
                    .map_or(idx_et, |s| s.element_type);

                let table_slot_opt = bundle.operand_slots.first().copied();
                let donated_out_opt = table_slot_opt
                    .and_then(|t_slot| donated_param_to_out.get(t_slot).copied().flatten())
                    .filter(|&o_idx| {
                        !sc_attr.has_probe_gather
                            && o_idx < output_count
                            && program.output_slots.get(o_idx) == Some(&bundle.output_slot)
                            && program.output_slots.iter().enumerate().all(|(idx, &s)| {
                                idx == o_idx
                                    || (Some(s) != table_slot_opt && s != bundle.output_slot)
                            })
                            && program
                                .instruction_bundles
                                .get((b_idx + 1)..)
                                .unwrap_or(&[])
                                .iter()
                                .all(|later| {
                                    later.operand_slots.iter().all(|&s| {
                                        Some(s) != table_slot_opt && s != bundle.output_slot
                                    })
                                })
                    });

                if let (Some(t_slot), Some(o_idx)) = (table_slot_opt, donated_out_opt) {
                    let ids_raw = op_refs.get(1).copied().unwrap_or(&[]);
                    let step_raw = op_refs.get(2).copied().unwrap_or(&[]);
                    let validated_ids = SimulatedTpuHal::decode_and_validate_sparsecore_ids(
                        sc_attr, idx_et, ids_raw,
                    )?;
                    pending_in_place.push(PendingInPlaceSparseCoreMutation {
                        donated_output_index: o_idx,
                        donated_input_param_index: t_slot,
                        attr: (**sc_attr).clone(),
                        elem_type: in_et,
                        validated_ids,
                        step_bytes: step_raw.to_vec(),
                        reduce_op: bundle.attrs.reduce_op_kind,
                    });
                    in_place_out_mask
                        .get_mut(o_idx)
                        .into_iter()
                        .for_each(|m| *m = true);
                    std::borrow::Cow::Borrowed(&[][..])
                } else if let Some(plan) = probed_step_plans.iter().find(|p| p.sc_b_idx == b_idx) {
                    std::borrow::Cow::Owned(Self::eval_probed_sparse_step_plan(
                        program,
                        plan,
                        sc_attr,
                        idx_et,
                        probe_et,
                        &op_refs,
                        &reg_borrowed,
                        bundle.attrs.reduce_op_kind,
                    )?)
                } else {
                    std::borrow::Cow::Owned(
                        SimulatedTpuHal::eval_sparsecore_embedding_update_checked(
                            sc_attr,
                            in_et,
                            idx_et,
                            probe_et,
                            &op_refs,
                            bundle.attrs.reduce_op_kind,
                        )?,
                    )
                }
            } else {
                let bundle_et = bundle
                    .attrs
                    .output_shape
                    .as_ref()
                    .map_or(default_et, |s| s.element_type);
                std::borrow::Cow::Owned(SimulatedTpuHal::eval_bundle_with_attrs(
                    bundle, bundle_et, &op_refs,
                ))
            };
            drop(op_refs);
            self.pc = bundle.pc_offset;
            self.cycles_executed = self.cycles_executed.saturating_add(1);
            let mut out_opt = Some(out_cow);
            for dst in reg_borrowed.iter_mut().skip(bundle.output_slot).take(1) {
                *dst = out_opt.take().unwrap_or_default();
                last_slot = Some(bundle.output_slot);
            }
            for &op_slot in &bundle.operand_slots {
                if op_slot != bundle.output_slot
                    && last_use_b_idx.get(op_slot).copied() == Some(b_idx)
                {
                    reg_borrowed.get_mut(op_slot).into_iter().for_each(|cell| {
                        if let std::borrow::Cow::Owned(dead_vec) =
                            std::mem::replace(cell, std::borrow::Cow::Borrowed(&[][..]))
                        {
                            super::emulator::recycle_large_hbm_slab(dead_vec);
                        }
                    });
                }
            }
        }

        let clone_fast = |sl: &[u8]| -> Vec<u8> {
            if sl.len() >= PARALLEL_MEMCPY_THRESHOLD_BYTES {
                super::emulator::copy_slice_to_uninit_large_hbm_slab(sl)
            } else {
                sl.to_vec()
            }
        };
        let mut outs = Vec::with_capacity(output_count);
        for out_idx in 0..output_count {
            if in_place_out_mask.get(out_idx).copied().unwrap_or(false) {
                outs.push(Vec::new());
                continue;
            }
            let bytes = program
                .output_slots
                .get(out_idx)
                .copied()
                .or(last_slot)
                .and_then(|slot| reg_borrowed.get_mut(slot).map(std::mem::take))
                .map_or_else(
                    || {
                        input_slices
                            .first()
                            .map_or_else(Vec::new, |sl| clone_fast(sl))
                    },
                    |c| match c {
                        std::borrow::Cow::Owned(v) => v,
                        std::borrow::Cow::Borrowed(sl) => clone_fast(sl),
                    },
                );
            outs.push(bytes);
        }
        Ok((outs, pending_in_place))
    }

    /// Evaluates a demand-driven [`ProbedSparseStepPlan`], validating all `n_rows` scatter IDs
    /// upfront while executing the deferred `Gather` + `FusedElementwise` optimizer step strictly
    /// on scatter positions matching `probe_ids`.
    ///
    /// # Arguments
    ///
    /// * `program` - Enclosing [`CompiledProgram`].
    /// * `plan` - Matched [`ProbedSparseStepPlan`] descriptor.
    /// * `sc_attr` - Fused [`crate::compiler::opcode::SparseCoreEmbeddingUpdateAttr`].
    /// * `idx_et` - Scatter index [`ElementType`].
    /// * `probe_et` - Probe index [`ElementType`].
    /// * `sc_op_refs` - Borrowed `[table, ids, step_placeholder, probe_ids]` slices.
    /// * `reg_borrowed` - Live borrowed register table.
    /// * `reduce_op` - Scatter combiner reduction op.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::EmbeddingScatterBoundsError`] if any scatter or probe index falls
    /// outside `0 .. sc_attr.table_rows`.
    #[allow(
        clippy::indexing_slicing,
        clippy::too_many_arguments,
        clippy::too_many_lines
    )]
    fn eval_probed_sparse_step_plan(
        program: &CompiledProgram,
        plan: &ProbedSparseStepPlan,
        sc_attr: &crate::compiler::opcode::SparseCoreEmbeddingUpdateAttr,
        idx_et: ElementType,
        probe_et: ElementType,
        sc_op_refs: &[&[u8]],
        reg_borrowed: &[std::borrow::Cow<'_, [u8]>],
        reduce_op: CollectiveReductionOp,
    ) -> LibTpuResult<Vec<u8>> {
        let table_raw = sc_op_refs.first().copied().unwrap_or(&[]);
        let ids_raw = sc_op_refs.get(1).copied().unwrap_or(&[]);
        let probe_raw = sc_op_refs.get(3).copied().unwrap_or(&[]);
        let validated_ids =
            SimulatedTpuHal::decode_and_validate_sparsecore_ids(sc_attr, idx_et, ids_raw)?;
        let probe_ids = SimulatedTpuHal::decode_signed_index_vec(probe_et, probe_raw);
        let mut bloom = 0_u64;
        for &p in &probe_ids {
            let h = u64::from_ne_bytes(p.to_ne_bytes()).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 58;
            bloom |= 1_u64 << h;
        }
        let mut matching_pos: Vec<usize> =
            Vec::with_capacity(probe_ids.len().min(validated_ids.len()));
        let mut sub_ids: Vec<i64> = Vec::with_capacity(probe_ids.len().min(validated_ids.len()));
        for (pos, &id_v) in validated_ids.iter().enumerate() {
            let h =
                u64::from_ne_bytes(id_v.to_ne_bytes()).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 58;
            if (bloom & (1_u64 << h)) != 0 && probe_ids.contains(&id_v) {
                matching_pos.push(pos);
                sub_ids.push(id_v);
            }
        }
        let k_rows = matching_pos.len();
        let row_bytes = plan.width.saturating_mul(4);
        let sub_step_bytes = if k_rows == 0 {
            Vec::new()
        } else {
            let step_b = &program.instruction_bundles[plan.step_b_idx];
            let sub_elems = k_rows.saturating_mul(plan.width);
            let mut mini_step = step_b.clone();
            if let Some(ref mut out_sh) = mini_step.attrs.output_shape {
                out_sh.dims = vec![
                    i64::try_from(k_rows).unwrap_or(1),
                    i64::try_from(plan.width).unwrap_or(1),
                ];
                out_sh.dynamic_dims = vec![false, false];
            }
            if let Some(ref mut dag) = mini_step.attrs.fused_dag {
                let full_elems = dag.output_elems;
                dag.output_elems = sub_elems;
                for st in &mut dag.external_strides {
                    if st.repeat_inner == 1 && st.mod_len == full_elems {
                        st.mod_len = sub_elems;
                    }
                }
            }
            let mut mini_owned_ops: Vec<Vec<u8>> = Vec::with_capacity(step_b.operand_slots.len());
            for (ext_i, &op_slot) in step_b.operand_slots.iter().enumerate() {
                if let Some(&(_, g_b_idx)) =
                    plan.deferred_gathers.iter().find(|&&(ei, _)| ei == ext_i)
                {
                    let g_b = &program.instruction_bundles[g_b_idx];
                    let g_tbl = reg_borrowed[g_b.operand_slots[0]].as_ref();
                    let g_idx_raw = reg_borrowed[g_b.operand_slots[1]].as_ref();
                    let g_rows = usize::try_from(g_b.attrs.input_shapes[0].dims[0])
                        .unwrap_or(1)
                        .max(1);
                    let max_r = g_rows.saturating_sub(1);
                    let mut sub_g_out = vec![0_u8; k_rows.saturating_mul(row_bytes)];
                    for (d_sl, &src_pos) in sub_g_out.chunks_exact_mut(row_bytes).zip(&matching_pos)
                    {
                        let raw_r = g_idx_raw
                            .get(src_pos * 4..src_pos * 4 + 4)
                            .and_then(|s| s.first_chunk::<4>())
                            .map_or(0_i32, |&b4| i32::from_le_bytes(b4));
                        let clamped_r = usize::try_from(raw_r.max(0)).unwrap_or(max_r).min(max_r);
                        let s_off = clamped_r.saturating_mul(row_bytes);
                        if let Some(s_sl) = g_tbl.get(s_off..s_off + row_bytes) {
                            d_sl.copy_from_slice(s_sl);
                        }
                    }
                    mini_owned_ops.push(sub_g_out);
                } else {
                    let full_raw = reg_borrowed[op_slot].as_ref();
                    let is_scalar = step_b
                        .attrs
                        .fused_dag
                        .as_ref()
                        .and_then(|d| d.external_strides.get(ext_i))
                        .is_some_and(|st| st.mod_len == 1);
                    if is_scalar {
                        mini_owned_ops.push(full_raw.to_vec());
                    } else {
                        let mut sub_op = vec![0_u8; k_rows.saturating_mul(row_bytes)];
                        for (d_sl, &src_pos) in
                            sub_op.chunks_exact_mut(row_bytes).zip(&matching_pos)
                        {
                            let s_off = src_pos.saturating_mul(row_bytes);
                            if let Some(s_sl) = full_raw.get(s_off..s_off + row_bytes) {
                                d_sl.copy_from_slice(s_sl);
                            }
                        }
                        mini_owned_ops.push(sub_op);
                    }
                }
            }
            let mini_refs: Vec<&[u8]> = mini_owned_ops.iter().map(Vec::as_slice).collect();
            SimulatedTpuHal::eval_bundle_with_attrs(&mini_step, ElementType::F32, &mini_refs)
        };
        SimulatedTpuHal::eval_probed_sparsecore_embedding_update(
            sc_attr,
            ElementType::F32,
            probe_et,
            table_raw,
            &sub_ids,
            &sub_step_bytes,
            probe_raw,
            reduce_op,
        )
    }

    /// Returns a zero-copy byte sub-slice of `src_sl` when `attrs` describes a unit-stride
    /// leading-axis slice (`[start0..limit0, 0..d1, ..., 0..dk]`) over byte-aligned elements.
    ///
    /// # Arguments
    ///
    /// * `src_sl` - Contiguous source operand byte slice.
    /// * `attrs` - `Slice` [`crate::compiler::InstructionAttrs`].
    fn try_contiguous_leading_slice<'a>(
        src_sl: &'a [u8],
        attrs: &crate::compiler::InstructionAttrs,
    ) -> Option<&'a [u8]> {
        let in_sh = attrs.input_shapes.first()?;
        let out_sh = attrs.output_shape.as_ref()?;
        let elem_bits = in_sh.element_type.bit_size();
        let lead_dim = usize::try_from(*in_sh.dims.first()?).ok()?.max(1);
        let start0 = *attrs.slice_starts.first()?;
        let limit0 = *attrs.slice_limits.first()?;
        let is_contiguous_rows = attrs.slice_starts.len() == in_sh.dims.len()
            && attrs.slice_limits.len() == in_sh.dims.len()
            && attrs.slice_strides.iter().all(|&s| s == 1)
            && in_sh.element_type == out_sh.element_type
            && elem_bits >= 8
            && start0 <= limit0
            && limit0 <= lead_dim
            && in_sh
                .dims
                .iter()
                .skip(1)
                .zip(attrs.slice_starts.iter().skip(1))
                .zip(attrs.slice_limits.iter().skip(1))
                .all(|((&d, &st), &lim)| st == 0 && i64::try_from(lim).ok() == Some(d));
        if !is_contiguous_rows {
            return None;
        }
        let row_bytes = (in_sh.element_count() / lead_dim) * (elem_bits / 8);
        src_sl.get(start0 * row_bytes..limit0 * row_bytes)
    }

    /// Evaluates or fetches from a 16-slot thread-local cache an immutable non-contiguous `Slice`
    /// over a stationary HBM slab (`src_tok`), registering its output slab token for GEMM panel hits.
    ///
    /// # Arguments
    ///
    /// * `program_hash64` - Non-zero sealed program hash (`CompiledProgram::sealed_resident_hash64`).
    /// * `src_tok` - Source [`super::emulator::core_engine::lookup_immutable_hbm_slab_token`] ID.
    /// * `b_idx` - Instruction bundle index within `program.instruction_bundles`.
    /// * `bundle` - `Slice` [`TpuInstructionBundle`].
    /// * `bundle_et` - Output [`ElementType`].
    /// * `src_sl` - Borrowed source HBM byte slice.
    fn resolve_stationary_borrowed_slice(
        program_hash64: u64,
        src_tok: u64,
        b_idx: usize,
        bundle: &TpuInstructionBundle,
        bundle_et: ElementType,
        src_sl: &[u8],
    ) -> std::rc::Rc<RegisteredStationarySlice> {
        thread_local! {
            /// Direct-mapped 16-slot thread-local cache of stationary `Slice` outputs.
            static SLICE_TLS_CACHE: RefCell<[StationarySliceCacheSlot; 16]> =
                const { RefCell::new([const { None }; 16]) };
        }
        let key = (program_hash64, src_tok, b_idx);
        let slot_idx =
            usize::try_from((program_hash64 ^ src_tok ^ u64::try_from(b_idx).unwrap_or(0)) & 15)
                .unwrap_or(0);
        SLICE_TLS_CACHE.with(|cell| {
            if let Some(Some((cached_key, cached_rc))) = cell.borrow().get(slot_idx)
                && *cached_key == key
            {
                return std::rc::Rc::clone(cached_rc);
            }
            let built = std::rc::Rc::new(RegisteredStationarySlice::new(
                SimulatedTpuHal::eval_bundle_with_attrs(bundle, bundle_et, &[src_sl]),
            ));
            for slot in cell.borrow_mut().iter_mut().skip(slot_idx).take(1) {
                *slot = Some((key, std::rc::Rc::clone(&built)));
            }
            built
        })
    }

    /// Resolves (and memoizes in thread-local storage for sealed resident programs) the borrowed
    /// register execution plan computed by [`Self::compute_borrowed_exec_plan`].
    ///
    /// # Arguments
    ///
    /// * `program` - Lowered [`CompiledProgram`] being evaluated.
    /// * `num_inputs` - Entry parameter count (`0 .. num_inputs` are never recycled early).
    /// * `reg_len` - Total register table capacity.
    #[allow(clippy::type_complexity)]
    fn resolve_borrowed_exec_plan(
        program: &CompiledProgram,
        num_inputs: usize,
        reg_len: usize,
    ) -> std::rc::Rc<(Vec<bool>, Vec<usize>, Vec<bool>, Vec<ProbedSparseStepPlan>)> {
        type PlanTuple = (Vec<bool>, Vec<usize>, Vec<bool>, Vec<ProbedSparseStepPlan>);
        type PlanCacheKey = (u64, usize, usize, usize);
        thread_local! {
            /// Direct-mapped 16-slot thread-local cache of borrowed execution plans for sealed programs.
            static PLAN_TLS_CACHE: RefCell<[Option<(PlanCacheKey, std::rc::Rc<PlanTuple>)>; 16]> =
                const { RefCell::new([const { None }; 16]) };
        }
        let hash = program.sealed_resident_hash64;
        if hash == 0 {
            return std::rc::Rc::new(Self::compute_borrowed_exec_plan(
                program, num_inputs, reg_len,
            ));
        }
        let key: PlanCacheKey = (hash, program.instruction_bundles.len(), num_inputs, reg_len);
        let slot_idx = usize::try_from(hash & 15).unwrap_or(0);
        PLAN_TLS_CACHE.with(|cell| {
            if let Some(Some((cached_key, cached_rc))) = cell.borrow().get(slot_idx)
                && *cached_key == key
            {
                return std::rc::Rc::clone(cached_rc);
            }
            let built = std::rc::Rc::new(Self::compute_borrowed_exec_plan(
                program, num_inputs, reg_len,
            ));
            for slot in cell.borrow_mut().iter_mut().skip(slot_idx).take(1) {
                *slot = Some((key, std::rc::Rc::clone(&built)));
            }
            built
        })
    }

    /// Computes `(elide_splat_bcast, last_use_bundle_idx, deferred_bundle_mask, probed_step_plans)`
    /// for [`Self::execute_compiled_program_borrowed_slices_with_donations`]:
    /// 1. `elide_splat_bcast[b_idx]`: `true` when bundle `b_idx` is a `>= 16`-element scalar
    ///    `BroadcastInDim` (`F32 | S32 | U32 | Pred`) whose consumers all natively broadcast `1`-element
    ///    operands alongside a full-length (`>= 16`) non-elided sibling operand.
    /// 2. `last_use_bundle_idx[slot]`: last bundle index reading temporary register `slot` (`>= num_inputs`),
    ///    enabling immediate intra-program `>= 64 MiB` slab recycling.
    /// 3. `deferred_bundle_mask` & `probed_step_plans`: demand-driven probed-row evaluation of
    ///    single-consumer `Gather` + `FusedElementwise` optimizer steps feeding a probed
    ///    `SparseCoreEmbeddingUpdateFused` (`has_probe_gather == true`).
    ///
    /// # Arguments
    ///
    /// * `program` - Lowered [`CompiledProgram`] being evaluated.
    /// * `num_inputs` - Entry parameter count (`0 .. num_inputs` are never recycled early).
    /// * `reg_len` - Total register table capacity.
    #[allow(
        clippy::indexing_slicing,
        clippy::too_many_lines,
        clippy::type_complexity
    )]
    fn compute_borrowed_exec_plan(
        program: &CompiledProgram,
        num_inputs: usize,
        reg_len: usize,
    ) -> (Vec<bool>, Vec<usize>, Vec<bool>, Vec<ProbedSparseStepPlan>) {
        use crate::compiler::TpuOpCode;
        let bundles = &program.instruction_bundles;
        let mut last_use = vec![usize::MAX; reg_len];
        let mut use_counts = vec![0_usize; reg_len];
        let mut def_bundle = vec![None; reg_len];
        for (b_idx, b) in bundles.iter().enumerate() {
            def_bundle[b.output_slot] = Some(b_idx);
            for &op_s in &b.operand_slots {
                use_counts[op_s] += 1;
                if op_s >= num_inputs {
                    last_use[op_s] = b_idx;
                }
            }
        }
        for &out_s in &program.output_slots {
            last_use[out_s] = usize::MAX;
        }
        bundles.last().into_iter().for_each(|last_b| {
            last_use[last_b.output_slot] = usize::MAX;
        });

        let mut elide_splat = vec![false; bundles.len()];
        let mut elided_slots = std::collections::BTreeSet::new();
        for (b_idx, b) in bundles.iter().enumerate() {
            let is_candidate = b.opcode == TpuOpCode::BroadcastInDim
                && b.operand_slots.len() == 1
                && b.attrs.broadcast_dims.is_empty()
                && !program.output_slots.contains(&b.output_slot)
                && b.attrs
                    .input_shapes
                    .first()
                    .is_some_and(|s| s.element_count() == 1)
                && b.attrs.output_shape.as_ref().is_some_and(|s| {
                    s.element_count() >= 16
                        && matches!(
                            s.element_type,
                            ElementType::F32
                                | ElementType::S32
                                | ElementType::U32
                                | ElementType::Pred
                        )
                });
            if is_candidate {
                let slot = b.output_slot;
                let mut has_consumer = false;
                let all_safe = bundles[b_idx + 1..].iter().all(|cb| {
                    if !cb.operand_slots.contains(&slot) {
                        return true;
                    }
                    has_consumer = true;
                    let op_ok = matches!(
                        cb.opcode,
                        TpuOpCode::AddF32
                            | TpuOpCode::AddS32
                            | TpuOpCode::SubF32
                            | TpuOpCode::MulF32
                            | TpuOpCode::DivF32
                            | TpuOpCode::Rem
                            | TpuOpCode::MaxF32
                            | TpuOpCode::MinF32
                            | TpuOpCode::And
                            | TpuOpCode::Or
                            | TpuOpCode::XorBytes
                            | TpuOpCode::CompareEq
                            | TpuOpCode::CompareLt
                            | TpuOpCode::CompareGt
                    );
                    let sibling_full = cb.operand_slots.len() == 2
                        && cb.operand_slots.iter().enumerate().any(|(pos, &os)| {
                            os != slot
                                && !elided_slots.contains(&os)
                                && cb
                                    .attrs
                                    .input_shapes
                                    .get(pos)
                                    .is_some_and(|sh| sh.element_count() >= 16)
                        });
                    op_ok && sibling_full
                });
                if has_consumer && all_safe {
                    elide_splat[b_idx] = true;
                    elided_slots.insert(slot);
                }
            }
        }

        let mut deferred_mask = vec![false; bundles.len()];
        let mut probed_plans: Vec<ProbedSparseStepPlan> = Vec::new();
        for (sc_idx, sc_b) in bundles.iter().enumerate() {
            if sc_b.opcode != TpuOpCode::SparseCoreEmbeddingUpdateFused {
                continue;
            }
            let Some(ref sc_attr) = sc_b.attrs.sparsecore_embedding_update else {
                continue;
            };
            let tbl_is_f32 = sc_b
                .attrs
                .input_shapes
                .first()
                .is_some_and(|s| s.element_type == ElementType::F32);
            if !sc_attr.has_probe_gather || !tbl_is_f32 || sc_attr.feature_width == 0 {
                continue;
            }
            let width = sc_attr.feature_width;
            let Some(&step_slot) = sc_b.operand_slots.get(2) else {
                continue;
            };
            if step_slot < num_inputs
                || program.output_slots.contains(&step_slot)
                || use_counts.get(step_slot).copied() != Some(1)
            {
                continue;
            }
            let Some(step_b_idx) = def_bundle.get(step_slot).copied().flatten() else {
                continue;
            };
            if step_b_idx >= sc_idx {
                continue;
            }
            let step_b = &bundles[step_b_idx];
            if step_b.opcode != TpuOpCode::FusedElementwise
                || step_b
                    .attrs
                    .output_shape
                    .as_ref()
                    .is_none_or(|s| s.element_type != ElementType::F32)
            {
                continue;
            }
            let Some(ref dag) = step_b.attrs.fused_dag else {
                continue;
            };
            if (dag.output_elems % width) != 0 {
                continue;
            }
            let n_rows = dag.output_elems / width;
            if n_rows < 32
                || !dag.external_strides.iter().all(|st| {
                    st.mod_len == 1 || (st.repeat_inner == 1 && st.mod_len == dag.output_elems)
                })
                || !step_b.attrs.input_shapes.iter().all(|s| {
                    s.element_type == ElementType::F32
                        && (s.element_count() == 1 || s.element_count() == dag.output_elems)
                })
            {
                continue;
            }
            let mut deferred_gathers: Vec<(usize, usize)> = Vec::new();
            for (ext_i, &op_s) in step_b.operand_slots.iter().enumerate() {
                if op_s >= num_inputs
                    && !program.output_slots.contains(&op_s)
                    && use_counts.get(op_s).copied() == Some(1)
                    && let Some(g_idx) = def_bundle.get(op_s).copied().flatten()
                    && g_idx < step_b_idx
                {
                    let g_b = &bundles[g_idx];
                    let is_2d_f32_row_gather = g_b.opcode == TpuOpCode::Gather
                        && g_b.operand_slots.len() == 2
                        && g_b.attrs.gather_operand_batching_dims.is_empty()
                        && matches!(g_b.attrs.collapsed_slice_dims.as_slice(), [] | [0])
                        && matches!(g_b.attrs.gather_start_index_map.as_slice(), [] | [0])
                        && g_b.attrs.gather_slice_sizes.first().copied().unwrap_or(1) == 1
                        && g_b
                            .attrs
                            .gather_slice_sizes
                            .get(1)
                            .copied()
                            .unwrap_or(width)
                            == width
                        && g_b.attrs.input_shapes.first().is_some_and(|s| {
                            s.element_type == ElementType::F32
                                && s.dims.len() == 2
                                && usize::try_from(s.dims.get(1).copied().unwrap_or(0)).ok()
                                    == Some(width)
                        })
                        && g_b.attrs.input_shapes.get(1).is_some_and(|s| {
                            s.element_type == ElementType::S32 && s.element_count() == n_rows
                        });
                    if is_2d_f32_row_gather {
                        deferred_gathers.push((ext_i, g_idx));
                    }
                }
            }
            for &(_, g_idx) in &deferred_gathers {
                deferred_mask[g_idx] = true;
            }
            deferred_mask[step_b_idx] = true;
            probed_plans.push(ProbedSparseStepPlan {
                sc_b_idx: sc_idx,
                step_b_idx,
                deferred_gathers,
                width,
            });
        }
        (elide_splat, last_use, deferred_mask, probed_plans)
    }

    /// Validates `[0, table_rows)` index bounds for any [`crate::compiler::opcode::TpuOpCode::SparseCoreEmbeddingUpdateFused`]
    /// instruction whose scatter `ids` / `probe_ids` come directly from entry parameter buffers.
    ///
    /// # Arguments
    ///
    /// * `program` - Lowered [`CompiledProgram`] being executed.
    /// * `input_slices` - Entry parameter byte slices.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::EmbeddingScatterBoundsError`] if any parameter-supplied scatter or
    /// probe index falls outside `0 .. attr.table_rows`.
    pub fn validate_program_embedding_bounds(
        program: &CompiledProgram,
        input_slices: &[&[u8]],
    ) -> LibTpuResult<()> {
        for bundle in &program.instruction_bundles {
            if bundle.opcode != crate::compiler::TpuOpCode::SparseCoreEmbeddingUpdateFused {
                continue;
            }
            let Some(ref sc_attr) = bundle.attrs.sparsecore_embedding_update else {
                continue;
            };
            let rows_i64 = i64::try_from(sc_attr.table_rows).unwrap_or(i64::MAX);
            if let Some(&ids_slot) = bundle.operand_slots.get(1)
                && let Some(&ids_raw) = input_slices.get(ids_slot)
            {
                let idx_et = bundle
                    .attrs
                    .input_shapes
                    .get(1)
                    .map_or(ElementType::S32, |s| s.element_type);
                for idx in SimulatedTpuHal::decode_signed_index_vec(idx_et, ids_raw) {
                    if idx < 0 || idx >= rows_i64 {
                        return Err(LibTpuError::EmbeddingScatterBoundsError(Box::new(
                            crate::error::EmbeddingScatterBoundsDetail {
                                table_rows: sc_attr.table_rows,
                                feature_width: sc_attr.feature_width,
                                offending_index: idx,
                                reason: String::from(
                                    "Scatter row index out of embedding table bounds",
                                ),
                            },
                        )));
                    }
                }
            }
            if sc_attr.has_probe_gather
                && let Some(&probe_slot) = bundle.operand_slots.get(3)
                && let Some(&probe_raw) = input_slices.get(probe_slot)
            {
                let probe_et = bundle
                    .attrs
                    .input_shapes
                    .get(3)
                    .map_or(ElementType::S32, |s| s.element_type);
                for p_idx in SimulatedTpuHal::decode_signed_index_vec(probe_et, probe_raw) {
                    if p_idx < 0 || p_idx >= rows_i64 {
                        return Err(LibTpuError::EmbeddingScatterBoundsError(Box::new(
                            crate::error::EmbeddingScatterBoundsDetail {
                                table_rows: sc_attr.table_rows,
                                feature_width: sc_attr.feature_width,
                                offending_index: p_idx,
                                reason: String::from(
                                    "Probe gather index out of embedding table bounds",
                                ),
                            },
                        )));
                    }
                }
            }
        }
        Ok(())
    }

    /// Executes a [`CompiledProgram`] across `input_buffers` and returns `output_count` output buffers.
    ///
    /// # Arguments
    ///
    /// * `program` - Lowered [`CompiledProgram`] containing VLIW instruction bundles and output slot mappings.
    /// * `input_buffers` - Input HBM tensor byte buffers transferred into VMEM slots `0..inputs.len()`.
    /// * `output_count` - Number of output tensor buffers requested by the caller.
    pub fn execute_compiled_program(
        &mut self,
        program: &CompiledProgram,
        input_buffers: Vec<Vec<u8>>,
        output_count: usize,
    ) -> Vec<Vec<u8>> {
        let typed_inputs: Vec<TypedRegisterSlot> = input_buffers
            .into_iter()
            .map(TypedRegisterSlot::Bytes)
            .collect();
        self.execute_compiled_program_typed_slots(program, typed_inputs, output_count)
    }

    /// Executes a [`CompiledProgram`] with strict output-slot validation, returning
    /// [`LibTpuError::ExecutionFailed`] if any declared `output_slots` index is out of bounds or empty.
    ///
    /// # Arguments
    ///
    /// * `program` - Lowered [`CompiledProgram`] to execute.
    /// * `input_buffers` - Input HBM tensor byte buffers.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::ExecutionFailed`] if `program.output_slots` is empty or references an
    /// unpopulated register slot.
    pub fn execute(
        &mut self,
        program: &CompiledProgram,
        input_buffers: Vec<Vec<u8>>,
    ) -> LibTpuResult<Vec<Vec<u8>>> {
        if program.output_slots.is_empty() {
            return Err(LibTpuError::ExecutionFailed {
                device_id: 0,
                reason: String::from("CompiledProgram has no declared output_slots"),
            });
        }
        let max_produced_slot = Self::max_slot_in_bundles(&program.instruction_bundles);
        for &slot in &program.output_slots {
            if slot > max_produced_slot.max(input_buffers.len().saturating_sub(1)) {
                return Err(LibTpuError::ExecutionFailed {
                    device_id: 0,
                    reason: format!(
                        "Output slot {slot} exceeds maximum populated VM register slot {max_produced_slot}"
                    ),
                });
            }
        }
        Ok(self.execute_compiled_program(program, input_buffers, program.output_slots.len()))
    }
}

/// Summary telemetry report returned by [`TpuCoreVmState::execute_imem_program`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VmExecutionReport {
    /// Final VLIW bundle program counter (`PC`).
    pub final_pc: u32,
    /// Number of 64-byte VLIW bundles retired during execution.
    pub bundles_retired: u64,
    /// Number of `D0` asynchronous DMA transfers completed between HBM and VMEM.
    pub dma_transfers: u64,
    /// Cumulative cycle counter on the `TensorCore` VM.
    pub cycles_executed: u64,
}

/// Alias for [`TpuCoreVmState`] (`DeepSeaVm` architectural VLIW execution engine).
pub type DeepSeaVm = TpuCoreVmState;

/// `SparseCore` optimizer algorithm for embedding weight updates (`SparseCoreOptimizer`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum SparseCoreOptimizer {
    /// Stochastic Gradient Descent (`w -= lr * g`).
    Sgd {
        /// Learning rate (`lr`).
        learning_rate: f32,
    },
    /// Adaptive Gradient (`accum += g * g; w -= lr * g / sqrt(accum + eps)`).
    Adagrad {
        /// Learning rate (`lr`).
        learning_rate: f32,
        /// Numerical stability epsilon (`eps`).
        epsilon: f32,
    },
    /// Adaptive Moment Estimation (`m = b1*m + (1-b1)*g; v = b2*v + (1-b2)*g^2; w -= lr * m / (sqrt(v) + eps)`).
    Adam {
        /// Learning rate (`lr`).
        learning_rate: f32,
        /// Exponential decay rate for first moment (`beta1`, e.g. `0.9`).
        beta1: f32,
        /// Exponential decay rate for second moment (`beta2`, e.g. `0.999`).
        beta2: f32,
        /// Numerical stability epsilon (`eps`, e.g. `1e-8`).
        epsilon: f32,
    },
    /// Follow-The-Regularized-Leader (`FTRL-Proximal`) sparse embedding optimizer.
    Ftrl {
        /// Learning rate (`lr`).
        learning_rate: f32,
        /// Learning rate power (`lr_power`, typically `-0.5`).
        learning_rate_power: f32,
        /// L1 regularization strength (`l1`).
        l1_regularization: f32,
        /// L2 regularization strength (`l2`).
        l2_regularization: f32,
    },
    /// Root Mean Square Propagation (`accum = decay * accum + (1 - decay) * g^2; mom = momentum * mom + lr * g / sqrt(accum + eps); w -= mom`).
    RmsProp {
        /// Learning rate (`lr`).
        learning_rate: f32,
        /// Discounting factor (`decay`, e.g. `0.9`).
        decay: f32,
        /// Momentum factor (`momentum`, e.g. `0.0` or `0.9`).
        momentum: f32,
        /// Numerical stability epsilon (`eps`).
        epsilon: f32,
    },
    /// Classical / Nesterov Momentum (`mom = momentum * mom + g; w -= lr * mom`).
    Momentum {
        /// Learning rate (`lr`).
        learning_rate: f32,
        /// Momentum decay factor (`momentum`, e.g. `0.9`).
        momentum: f32,
    },
    /// Evolved Sign Momentum (`Lion`: `c = b1 * m + (1 - b1) * g; w -= lr * (sign(c) + wd * w); m = b2 * m + (1 - b2) * g`).
    Lion {
        /// Learning rate (`lr`).
        learning_rate: f32,
        /// Update interpolation factor (`beta1`, e.g. `0.9`).
        beta1: f32,
        /// EMA momentum factor (`beta2`, e.g. `0.99`).
        beta2: f32,
        /// Decoupled weight decay (`weight_decay`).
        weight_decay: f32,
    },
    /// Adaptive Delta (`Adadelta`: `acc = rho*acc + (1-rho)*g^2; update = g * sqrt(upd + eps) / sqrt(acc + eps); upd = rho*upd + (1-rho)*update^2; w -= lr * update`).
    Adadelta {
        /// Learning rate (`lr`).
        learning_rate: f32,
        /// Exponential decay factor (`rho`, e.g. `0.95`).
        rho: f32,
        /// Numerical stability epsilon (`eps`).
        epsilon: f32,
    },
    /// Adaptive Gradient with Momentum (`AdagradMomentum`).
    AdagradMomentum {
        /// Learning rate (`lr`).
        learning_rate: f32,
        /// Momentum decay factor (`momentum`).
        momentum: f32,
        /// Numerical stability epsilon (`eps`).
        epsilon: f32,
    },
    /// Bounded Adaptive Gradient (`BoundedAdagrad`) clamping accumulator updates by `max_accumulator`.
    BoundedAdagrad {
        /// Learning rate (`lr`).
        learning_rate: f32,
        /// Upper bound on accumulator value (`max_accumulator`).
        max_accumulator: f32,
        /// Numerical stability epsilon (`eps`).
        epsilon: f32,
    },
    /// Centered Root Mean Square Propagation (`CenteredRmsProp`) maintaining running gradient mean and variance.
    CenteredRmsProp {
        /// Learning rate (`lr`).
        learning_rate: f32,
        /// Discounting factor (`rho`).
        rho: f32,
        /// Momentum factor (`momentum`).
        momentum: f32,
        /// Numerical stability epsilon (`eps`).
        epsilon: f32,
    },
    /// Frequency-Aware Adagrad (`FrequencyAwareAdagrad`) scaling updates by row occurrence frequency.
    FrequencyAwareAdagrad {
        /// Learning rate (`lr`).
        learning_rate: f32,
        /// Frequency exponent (`weight_decay_exponent`).
        frequency_exponent: f32,
        /// Numerical stability epsilon (`eps`).
        epsilon: f32,
    },
    /// MDL Adagrad Light (`MdlAdagradLight`) minimum description length regularized Adagrad.
    MdlAdagradLight {
        /// Learning rate (`lr`).
        learning_rate: f32,
        /// MDL L2 shrinkage weight (`l2`).
        mdl_regularization: f32,
        /// Numerical stability epsilon (`eps`).
        epsilon: f32,
    },
    /// Online Yogi (`OnlineYogi`: `v = v - (1-b2)*sign(v - g^2)*g^2`).
    OnlineYogi {
        /// Learning rate (`lr`).
        learning_rate: f32,
        /// First-moment decay (`beta1`).
        beta1: f32,
        /// Second-moment Yogi factor (`beta2`).
        beta2: f32,
        /// Numerical stability epsilon (`eps`).
        epsilon: f32,
    },
    /// Proximal Adaptive Gradient (`ProximalAdagrad`) with L1/L2 proximal shrinkage.
    ProximalAdagrad {
        /// Learning rate (`lr`).
        learning_rate: f32,
        /// L1 proximal regularization (`l1`).
        l1_regularization: f32,
        /// L2 proximal regularization (`l2`).
        l2_regularization: f32,
        /// Numerical stability epsilon (`eps`).
        epsilon: f32,
    },
    /// Proximal Yogi (`ProximalYogi`) combining Yogi second-moment updates with L1/L2 shrinkage.
    ProximalYogi {
        /// Learning rate (`lr`).
        learning_rate: f32,
        /// First-moment decay (`beta1`).
        beta1: f32,
        /// Second-moment decay (`beta2`).
        beta2: f32,
        /// L1 regularization (`l1`).
        l1_regularization: f32,
        /// L2 regularization (`l2`).
        l2_regularization: f32,
        /// Numerical stability epsilon (`eps`).
        epsilon: f32,
    },
    /// Direct weight assignment (`Assign`: `w = g`).
    Assign,
    /// Custom user-defined VLIW optimizer program (`UserDefinedProgram`: `w -= scale * g + decay * w`).
    UserDefinedProgram {
        /// Custom gradient scale factor.
        gradient_scale: f32,
        /// Custom weight decay factor.
        weight_decay: f32,
    },
}

/// Architectural `SparseCore` (`SC0`..`SC3`) embedding gather & scatter-update state machine (`SparseCoreVmState`).
#[derive(Debug, Clone, PartialEq)]
pub struct SparseCoreVmState {
    /// `SparseCore` ordinal index (`0..4`).
    pub core_index: u32,
    /// Flattened `[vocab_size, embedding_dim]` embedding table weights in HBM/VMEM.
    pub table_weights: Vec<f32>,
    /// Flattened `[vocab_size, embedding_dim]` primary accumulator / first-moment (`m` / `accum`) state.
    pub accumulator: Vec<f32>,
    /// Flattened `[vocab_size, embedding_dim]` secondary auxiliary (`v` / `mom` / `linear`) state.
    pub secondary_state: Vec<f32>,
    /// Vocabulary row count.
    pub vocab_size: usize,
    /// Embedding vector width (`dimension`).
    pub embedding_dim: usize,
    /// Total sparse gather/scatter steps executed.
    pub steps_executed: u64,
}

impl SparseCoreVmState {
    /// Creates a new [`SparseCoreVmState`] for a table of shape `[vocab_size, embedding_dim]`.
    ///
    /// # Arguments
    ///
    /// * `core_index` - `SparseCore` ordinal (`0..4`).
    /// * `vocab_size` - Number of rows in the embedding table.
    /// * `embedding_dim` - Width of each embedding row.
    /// * `initial_fill` - Initial weight scalar (`e.g. 0.1`).
    #[must_use]
    pub fn new(
        core_index: u32,
        vocab_size: usize,
        embedding_dim: usize,
        initial_fill: f32,
    ) -> Self {
        let len = vocab_size.saturating_mul(embedding_dim).max(1);
        Self {
            core_index,
            table_weights: vec![initial_fill; len],
            accumulator: vec![0.1_f32; len],
            secondary_state: vec![0.0_f32; len],
            vocab_size: vocab_size.max(1),
            embedding_dim: embedding_dim.max(1),
            steps_executed: 0,
        }
    }

    /// Executes a deduplicated sparse embedding lookup (`Gather`) for `row_ids`.
    ///
    /// # Arguments
    ///
    /// * `row_ids` - Slice of vocabulary row indices to gather.
    #[must_use]
    pub fn sparse_gather(&mut self, row_ids: &[u32]) -> Vec<f32> {
        let mut out = Vec::with_capacity(row_ids.len() * self.embedding_dim);
        for &raw_id in row_ids {
            let row = (raw_id as usize) % self.vocab_size;
            let start = row * self.embedding_dim;
            for col in 0..self.embedding_dim {
                let val = self.table_weights.get(start + col).copied().unwrap_or(0.0);
                out.push(val);
            }
        }
        self.steps_executed = self.steps_executed.wrapping_add(1);
        out
    }

    /// Applies sparse gradients to `row_ids` using `optimizer` (`ScatterAccumulate`).
    ///
    /// # Arguments
    ///
    /// * `row_ids` - Vocabulary row indices receiving gradient updates.
    /// * `gradients` - Flattened gradient slice (`row_ids.len() * embedding_dim`).
    /// * `optimizer` - [`SparseCoreOptimizer`] update rule (`Sgd`, `Adagrad`, `Adam`, `Ftrl`, `RmsProp`, `Momentum`, or `Lion`).
    pub fn sparse_scatter_update(
        &mut self,
        row_ids: &[u32],
        gradients: &[f32],
        optimizer: SparseCoreOptimizer,
    ) {
        for (i, &raw_id) in row_ids.iter().enumerate() {
            let row = (raw_id as usize) % self.vocab_size;
            let row_base = row * self.embedding_dim;
            let grad_base = i * self.embedding_dim;
            for col in 0..self.embedding_dim {
                let g = gradients.get(grad_base + col).copied().unwrap_or(0.0);
                let idx = row_base + col;
                self.update_single_element(idx, g, optimizer);
            }
        }
        self.steps_executed = self.steps_executed.wrapping_add(1);
    }

    /// Updates a single embedding parameter element at `idx` with gradient `g` and `optimizer`.
    ///
    /// # Arguments
    ///
    /// * `idx` - Flattened parameter index (`row * embedding_dim + col`).
    /// * `g` - Scalar gradient value.
    /// * `optimizer` - [`SparseCoreOptimizer`] update rule.
    #[allow(
        clippy::too_many_lines,
        clippy::cast_precision_loss,
        clippy::suboptimal_flops
    )]
    fn update_single_element(&mut self, idx: usize, g: f32, optimizer: SparseCoreOptimizer) {
        match optimizer {
            SparseCoreOptimizer::Sgd { learning_rate } => {
                self.table_weights.get_mut(idx).into_iter().for_each(|w| {
                    *w = learning_rate.mul_add(-g, *w);
                });
            }
            SparseCoreOptimizer::Adagrad {
                learning_rate,
                epsilon,
            } => {
                let mut new_acc = 0.1_f32;
                self.accumulator.get_mut(idx).into_iter().for_each(|acc| {
                    *acc = g.mul_add(g, *acc);
                    new_acc = *acc;
                });
                let delta = learning_rate * g / (new_acc + epsilon).sqrt();
                self.table_weights.get_mut(idx).into_iter().for_each(|w| {
                    *w -= delta;
                });
            }
            SparseCoreOptimizer::Adam {
                learning_rate,
                beta1,
                beta2,
                epsilon,
            } => {
                self.apply_adam_element(idx, g, learning_rate, beta1, beta2, epsilon);
            }
            SparseCoreOptimizer::Ftrl {
                learning_rate,
                learning_rate_power,
                l1_regularization,
                l2_regularization,
            } => {
                self.apply_ftrl_element(
                    idx,
                    g,
                    learning_rate,
                    learning_rate_power,
                    l1_regularization,
                    l2_regularization,
                );
            }
            SparseCoreOptimizer::RmsProp {
                learning_rate,
                decay,
                momentum,
                epsilon,
            } => {
                self.apply_rmsprop_element(idx, g, learning_rate, decay, momentum, epsilon);
            }
            SparseCoreOptimizer::Momentum {
                learning_rate,
                momentum,
            } => {
                let mut mom_val = 0.0_f32;
                self.secondary_state
                    .get_mut(idx)
                    .into_iter()
                    .for_each(|mom| {
                        *mom = momentum.mul_add(*mom, g);
                        mom_val = *mom;
                    });
                self.table_weights.get_mut(idx).into_iter().for_each(|w| {
                    *w = learning_rate.mul_add(-mom_val, *w);
                });
            }
            SparseCoreOptimizer::Lion {
                learning_rate,
                beta1,
                beta2,
                weight_decay,
            } => {
                let m_prev = self.accumulator.get(idx).copied().unwrap_or(0.0);
                let c = beta1.mul_add(m_prev, (1.0 - beta1) * g);
                let sign_c = c.signum();
                self.table_weights.get_mut(idx).into_iter().for_each(|w| {
                    *w = learning_rate.mul_add(-weight_decay.mul_add(*w, sign_c), *w);
                });
                self.accumulator.get_mut(idx).into_iter().for_each(|m| {
                    *m = beta2.mul_add(*m, (1.0 - beta2) * g);
                });
            }
            SparseCoreOptimizer::Adadelta {
                learning_rate,
                rho,
                epsilon,
            } => {
                let acc_prev = self.accumulator.get(idx).copied().unwrap_or(0.1);
                let acc_new = rho.mul_add(acc_prev, (1.0 - rho) * g * g);
                let upd_prev = self.secondary_state.get(idx).copied().unwrap_or(0.0);
                let step = g * (upd_prev + epsilon).sqrt() / (acc_new + epsilon).sqrt();
                let upd_new = rho.mul_add(upd_prev, (1.0 - rho) * step * step);
                self.accumulator
                    .get_mut(idx)
                    .into_iter()
                    .for_each(|a| *a = acc_new);
                self.secondary_state
                    .get_mut(idx)
                    .into_iter()
                    .for_each(|u| *u = upd_new);
                self.table_weights
                    .get_mut(idx)
                    .into_iter()
                    .for_each(|w| *w = learning_rate.mul_add(-step, *w));
            }
            SparseCoreOptimizer::AdagradMomentum {
                learning_rate,
                momentum,
                epsilon,
            } => {
                let acc_new = g.mul_add(g, self.accumulator.get(idx).copied().unwrap_or(0.1));
                let scaled_g = g / (acc_new + epsilon).sqrt();
                let mom_new = momentum.mul_add(
                    self.secondary_state.get(idx).copied().unwrap_or(0.0),
                    scaled_g,
                );
                self.accumulator
                    .get_mut(idx)
                    .into_iter()
                    .for_each(|a| *a = acc_new);
                self.secondary_state
                    .get_mut(idx)
                    .into_iter()
                    .for_each(|m| *m = mom_new);
                self.table_weights
                    .get_mut(idx)
                    .into_iter()
                    .for_each(|w| *w = learning_rate.mul_add(-mom_new, *w));
            }
            SparseCoreOptimizer::BoundedAdagrad {
                learning_rate,
                max_accumulator,
                epsilon,
            } => {
                let acc_new = g
                    .mul_add(g, self.accumulator.get(idx).copied().unwrap_or(0.1))
                    .min(max_accumulator.max(0.1));
                self.accumulator
                    .get_mut(idx)
                    .into_iter()
                    .for_each(|a| *a = acc_new);
                let delta = learning_rate * g / (acc_new + epsilon).sqrt();
                self.table_weights
                    .get_mut(idx)
                    .into_iter()
                    .for_each(|w| *w -= delta);
            }
            SparseCoreOptimizer::CenteredRmsProp {
                learning_rate,
                rho,
                momentum,
                epsilon,
            } => {
                let mean_sq = rho.mul_add(
                    self.accumulator.get(idx).copied().unwrap_or(0.1),
                    (1.0 - rho) * g * g,
                );
                let mean_g = rho.mul_add(
                    self.secondary_state.get(idx).copied().unwrap_or(0.0),
                    (1.0 - rho) * g,
                );
                let var = (mean_sq - mean_g * mean_g).max(0.0);
                let step = (learning_rate * g / (var + epsilon).sqrt()) * (1.0 + momentum);
                self.accumulator
                    .get_mut(idx)
                    .into_iter()
                    .for_each(|a| *a = mean_sq);
                self.secondary_state
                    .get_mut(idx)
                    .into_iter()
                    .for_each(|s| *s = mean_g);
                self.table_weights
                    .get_mut(idx)
                    .into_iter()
                    .for_each(|w| *w -= step);
            }
            SparseCoreOptimizer::FrequencyAwareAdagrad {
                learning_rate,
                frequency_exponent,
                epsilon,
            } => {
                let freq = (self.steps_executed.max(1) as f32).powf(frequency_exponent);
                let acc_new = g.mul_add(g, self.accumulator.get(idx).copied().unwrap_or(0.1));
                self.accumulator
                    .get_mut(idx)
                    .into_iter()
                    .for_each(|a| *a = acc_new);
                let delta = (learning_rate / freq.max(1e-6)) * g / (acc_new + epsilon).sqrt();
                self.table_weights
                    .get_mut(idx)
                    .into_iter()
                    .for_each(|w| *w -= delta);
            }
            SparseCoreOptimizer::MdlAdagradLight {
                learning_rate,
                mdl_regularization,
                epsilon,
            } => {
                let acc_new = g.mul_add(g, self.accumulator.get(idx).copied().unwrap_or(0.1));
                self.accumulator
                    .get_mut(idx)
                    .into_iter()
                    .for_each(|a| *a = acc_new);
                self.table_weights.get_mut(idx).into_iter().for_each(|w| {
                    let eff_g = mdl_regularization.mul_add(*w, g);
                    *w -= learning_rate * eff_g / (acc_new + epsilon).sqrt();
                });
            }
            SparseCoreOptimizer::OnlineYogi {
                learning_rate,
                beta1,
                beta2,
                epsilon,
            } => {
                let m_new = beta1.mul_add(
                    self.accumulator.get(idx).copied().unwrap_or(0.0),
                    (1.0 - beta1) * g,
                );
                let v_prev = self.secondary_state.get(idx).copied().unwrap_or(0.1);
                let g2 = g * g;
                let v_new = (v_prev - (1.0 - beta2) * (v_prev - g2).signum() * g2).max(1e-8);
                self.accumulator
                    .get_mut(idx)
                    .into_iter()
                    .for_each(|m| *m = m_new);
                self.secondary_state
                    .get_mut(idx)
                    .into_iter()
                    .for_each(|v| *v = v_new);
                self.table_weights
                    .get_mut(idx)
                    .into_iter()
                    .for_each(|w| *w -= learning_rate * m_new / (v_new.sqrt() + epsilon));
            }
            SparseCoreOptimizer::ProximalAdagrad {
                learning_rate,
                l1_regularization,
                l2_regularization,
                epsilon,
            } => {
                let acc_new = g.mul_add(g, self.accumulator.get(idx).copied().unwrap_or(0.1));
                self.accumulator
                    .get_mut(idx)
                    .into_iter()
                    .for_each(|a| *a = acc_new);
                let lr_eff = learning_rate / (acc_new + epsilon).sqrt();
                self.table_weights.get_mut(idx).into_iter().for_each(|w| {
                    let prox = *w - lr_eff * g;
                    let shrunk = (prox.abs() - lr_eff * l1_regularization).max(0.0) * prox.signum();
                    *w = shrunk / (1.0 + lr_eff * l2_regularization);
                });
            }
            SparseCoreOptimizer::ProximalYogi {
                learning_rate,
                beta1,
                beta2,
                l1_regularization,
                l2_regularization,
                epsilon,
            } => {
                let m_new = beta1.mul_add(
                    self.accumulator.get(idx).copied().unwrap_or(0.0),
                    (1.0 - beta1) * g,
                );
                let v_prev = self.secondary_state.get(idx).copied().unwrap_or(0.1);
                let g2 = g * g;
                let v_new = (v_prev - (1.0 - beta2) * (v_prev - g2).signum() * g2).max(1e-8);
                self.accumulator
                    .get_mut(idx)
                    .into_iter()
                    .for_each(|m| *m = m_new);
                self.secondary_state
                    .get_mut(idx)
                    .into_iter()
                    .for_each(|v| *v = v_new);
                let lr_eff = learning_rate / (v_new.sqrt() + epsilon);
                self.table_weights.get_mut(idx).into_iter().for_each(|w| {
                    let prox = *w - lr_eff * m_new;
                    let shrunk = (prox.abs() - lr_eff * l1_regularization).max(0.0) * prox.signum();
                    *w = shrunk / (1.0 + lr_eff * l2_regularization);
                });
            }
            SparseCoreOptimizer::Assign => {
                self.table_weights
                    .get_mut(idx)
                    .into_iter()
                    .for_each(|w| *w = g);
            }
            SparseCoreOptimizer::UserDefinedProgram {
                gradient_scale,
                weight_decay,
            } => {
                self.table_weights.get_mut(idx).into_iter().for_each(|w| {
                    *w -= gradient_scale.mul_add(g, weight_decay * *w);
                });
            }
        }
    }

    /// Applies an `FTRL-Proximal` update step to a single parameter element at `idx`.
    ///
    /// # Arguments
    ///
    /// * `idx` - Flattened parameter index.
    /// * `g` - Scalar gradient value.
    /// * `learning_rate` - Learning rate (`lr`).
    /// * `learning_rate_power` - Learning rate power (`lr_power`).
    /// * `l1_regularization` - L1 regularization strength.
    /// * `l2_regularization` - L2 regularization strength.
    fn apply_ftrl_element(
        &mut self,
        idx: usize,
        g: f32,
        learning_rate: f32,
        learning_rate_power: f32,
        l1_regularization: f32,
        l2_regularization: f32,
    ) {
        let old_acc = self.accumulator.get(idx).copied().unwrap_or(0.1).max(1e-8);
        let new_acc = g.mul_add(g, old_acc);
        self.accumulator.get_mut(idx).into_iter().for_each(|acc| {
            *acc = new_acc;
        });
        let sigma = (new_acc.powf(-learning_rate_power) - old_acc.powf(-learning_rate_power))
            / learning_rate.max(1e-8);
        let w_prev = self.table_weights.get(idx).copied().unwrap_or(0.0);
        let mut z_val = 0.0_f32;
        self.secondary_state.get_mut(idx).into_iter().for_each(|z| {
            *z += sigma.mul_add(-w_prev, g);
            z_val = *z;
        });
        let sign_z = z_val.signum();
        let new_w = if z_val.abs() <= l1_regularization {
            0.0_f32
        } else {
            let denom = 2.0_f32.mul_add(
                l2_regularization,
                new_acc.powf(-learning_rate_power) / learning_rate.max(1e-8),
            );
            sign_z.mul_add(l1_regularization, -z_val) / denom.max(1e-8)
        };
        self.table_weights.get_mut(idx).into_iter().for_each(|w| {
            *w = new_w;
        });
    }

    /// Applies an `Adam` update step to a single parameter element at `idx`.
    ///
    /// # Arguments
    ///
    /// * `idx` - Flattened parameter index.
    /// * `g` - Scalar gradient value.
    /// * `learning_rate` - Learning rate (`lr`).
    /// * `beta1` - First-moment decay (`beta1`).
    /// * `beta2` - Second-moment decay (`beta2`).
    /// * `epsilon` - Stability epsilon (`eps`).
    fn apply_adam_element(
        &mut self,
        idx: usize,
        g: f32,
        learning_rate: f32,
        beta1: f32,
        beta2: f32,
        epsilon: f32,
    ) {
        let mut m_val = 0.0_f32;
        self.accumulator.get_mut(idx).into_iter().for_each(|m| {
            *m = beta1.mul_add(*m, (1.0 - beta1) * g);
            m_val = *m;
        });
        let mut v_val = 0.0_f32;
        self.secondary_state.get_mut(idx).into_iter().for_each(|v| {
            *v = beta2.mul_add(*v, (1.0 - beta2) * g * g);
            v_val = *v;
        });
        let delta = learning_rate * m_val / (v_val.sqrt() + epsilon);
        self.table_weights.get_mut(idx).into_iter().for_each(|w| {
            *w -= delta;
        });
    }

    /// Applies an `RMSProp` update step to a single parameter element at `idx`.
    ///
    /// # Arguments
    ///
    /// * `idx` - Flattened parameter index.
    /// * `g` - Scalar gradient value.
    /// * `learning_rate` - Learning rate (`lr`).
    /// * `decay` - Discounting factor (`decay`).
    /// * `momentum` - Momentum factor (`momentum`).
    /// * `epsilon` - Stability epsilon (`eps`).
    fn apply_rmsprop_element(
        &mut self,
        idx: usize,
        g: f32,
        learning_rate: f32,
        decay: f32,
        momentum: f32,
        epsilon: f32,
    ) {
        let mut acc_val = 0.1_f32;
        self.accumulator.get_mut(idx).into_iter().for_each(|acc| {
            *acc = decay.mul_add(*acc, (1.0 - decay) * g * g);
            acc_val = *acc;
        });
        let mut mom_val = 0.0_f32;
        self.secondary_state
            .get_mut(idx)
            .into_iter()
            .for_each(|mom| {
                *mom = momentum.mul_add(*mom, learning_rate * g / (acc_val + epsilon).sqrt());
                mom_val = *mom;
            });
        self.table_weights.get_mut(idx).into_iter().for_each(|w| {
            *w -= mom_val;
        });
    }

    /// Executes a compiled [`crate::proto::SparseCoreProgramProto`] (`BarnaCore` `SCv1`/`SCv2`),
    /// performing CSR coordinate sorting, unique ID deduplication, `HBM -> Spmem` gather DMA,
    /// and in-place optimizer scatter updates.
    ///
    /// # Arguments
    ///
    /// * `program` - Compiled [`crate::proto::SparseCoreProgramProto`] descriptor.
    /// * `raw_row_ids` - Unsorted sparse vocabulary row indices.
    /// * `gradients` - Optional gradient slice for backward scatter-update passes.
    #[must_use]
    pub fn execute_sparse_program(
        &mut self,
        program: &crate::proto::SparseCoreProgramProto,
        raw_row_ids: &[u32],
        gradients: Option<&[f32]>,
    ) -> Vec<f32> {
        // 1. CSR coordinate sort and deduplication
        let mut deduped_ids = raw_row_ids.to_vec();
        deduped_ids.sort_unstable();
        deduped_ids.dedup();

        // 2. Gather embeddings for deduplicated IDs
        let gathered = self.sparse_gather(&deduped_ids);

        // 3. Apply optimizer scatter update using supplied gradients or gathered embeddings
        let grads = gradients.unwrap_or(&gathered);
        let opt = match program.optimizer_opcode {
            1 => SparseCoreOptimizer::Adam {
                learning_rate: 0.01,
                beta1: 0.9,
                beta2: 0.999,
                epsilon: 1e-8,
            },
            2 => SparseCoreOptimizer::Ftrl {
                learning_rate: 0.05,
                learning_rate_power: -0.5,
                l1_regularization: 0.001,
                l2_regularization: 0.01,
            },
            3 => SparseCoreOptimizer::Sgd {
                learning_rate: 0.05,
            },
            4 => SparseCoreOptimizer::Lion {
                learning_rate: 0.01,
                beta1: 0.9,
                beta2: 0.99,
                weight_decay: 0.01,
            },
            _ => SparseCoreOptimizer::Adagrad {
                learning_rate: 0.05,
                epsilon: 1e-6,
            },
        };
        self.sparse_scatter_update(&deduped_ids, grads, opt);

        gathered
    }

    /// Executes a compiled [`crate::proto::SparseCoreProgramProto`] directly over raw `hbm` embedding
    /// table bytes, performing DMA gather/scatter across `program.dma_descriptors` and writing updated
    /// `f32` embedding weights back to `hbm`.
    ///
    /// # Arguments
    ///
    /// * `program` - Compiled [`crate::proto::SparseCoreProgramProto`] binary descriptor.
    /// * `hbm` - Mutable HBM byte slice backing the embedding table.
    pub fn execute_sparse_core_program(
        &mut self,
        program: &crate::proto::SparseCoreProgramProto,
        hbm: &mut [u8],
    ) {
        let mut row_ids: Vec<u32> = program
            .dma_descriptors
            .iter()
            .map(|d| d.descriptor_id)
            .collect();
        if row_ids.is_empty() {
            row_ids.push(0);
        }
        let gathered = self.execute_sparse_program(program, &row_ids, None);
        for (dst_chunk, &val) in hbm.chunks_exact_mut(4).zip(gathered.iter()) {
            dst_chunk.copy_from_slice(&val.to_le_bytes());
        }
    }
}

/// Architectural state of one of the 4 `SparseCore` (`scs_0..scs_3`) tile processors on a TPU v5p/v6e/v7x chip.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SparseCoreSubcoreState {
    /// Subcore index (`0..=3`).
    pub scs_index: u8,
    /// Current `SparseCore` microcode program counter.
    pub pc: u64,
    /// 16 scalar registers (`SREG[0..15]`).
    pub sregs: [u32; 16],
    /// Local `Spmem` scratchpad memory buffer (`16 KiB` default).
    pub spmem_scratch: Vec<u8>,
    /// Total sparse embedding row lookups completed by this subcore.
    pub completed_lookups: u64,
    /// Total active execution cycles recorded on this subcore.
    pub busy_cycles: u64,
}

impl SparseCoreSubcoreState {
    /// Creates a new initialized [`SparseCoreSubcoreState`] for `scs_index`.
    ///
    /// # Arguments
    ///
    /// * `scs_index` - Subcore index (`0..=3`).
    #[must_use]
    pub fn new(scs_index: u8) -> Self {
        Self {
            scs_index,
            pc: 0,
            sregs: [0; 16],
            spmem_scratch: vec![0_u8; 4096],
            completed_lookups: 0,
            busy_cycles: 0,
        }
    }
}

/// Multi-core TPU chip execution state machine (`tc_0`, `tc_1`, and `scs_0..scs_3`).
///
/// Combines dual `TensorCore`s (`tc_0`, `tc_1`), 4 `SparseCore` subcores (`scs_0..scs_3`),
/// shared BAR0/HBM `SyncFlag` counters (`0..255`), and on-chip `ICI` Megacore semaphores (`0..63`).
#[derive(Debug, Clone)]
pub struct MultiCoreChipVmState {
    /// Target TPU hardware generation.
    pub generation: crate::types::TpuGeneration,
    /// Primary `TensorCore 0` (`tc_0`) cycle-accurate VLIW state machine.
    pub tc_0: DeepSeaVm,
    /// Secondary `TensorCore 1` (`tc_1`) cycle-accurate VLIW state machine.
    pub tc_1: DeepSeaVm,
    /// Four `SparseCore` tile subcores (`scs_0..scs_3`).
    pub sparse_cores: [SparseCoreSubcoreState; 4],
    /// Shared chip-wide synchronization flags (`BAR0_CSR_SYNC_FLAG_BASE`, `0..255`).
    pub shared_sync_flags: [u32; 256],
    /// On-chip Megacore / ICI hardware semaphores (`0..63`).
    pub ici_semaphores: [u32; 64],
}

impl MultiCoreChipVmState {
    /// Creates a new [`MultiCoreChipVmState`] for `generation` with `hbm_bytes_per_core`.
    ///
    /// # Arguments
    ///
    /// * `generation` - Target [`crate::types::TpuGeneration`].
    /// * `_hbm_bytes_per_core` - HBM capacity in bytes allocated per `TensorCore`.
    #[must_use]
    pub fn new(generation: crate::types::TpuGeneration, _hbm_bytes_per_core: usize) -> Self {
        Self {
            generation,
            tc_0: DeepSeaVm::new(),
            tc_1: DeepSeaVm::new(),
            sparse_cores: [
                SparseCoreSubcoreState::new(0),
                SparseCoreSubcoreState::new(1),
                SparseCoreSubcoreState::new(2),
                SparseCoreSubcoreState::new(3),
            ],
            shared_sync_flags: [0; 256],
            ici_semaphores: [0; 64],
        }
    }

    /// Executes `program` concurrently across `tc_0`, `tc_1`, and `sparse_cores[0..4]`,
    /// performing `SparseCore` embedding gather/scatter offloading and on-chip Megacore ICI
    /// collective synchronization (`AllReduce`, `AllGather`, `ReduceScatter`, `CollectivePermute`).
    ///
    /// # Arguments
    /// Advances `SparseCore` (`SC0..SC3`) and `ICI` semaphore telemetry counters for `program`
    /// without redundantly executing `tc_0` and `tc_1` bundles.
    ///
    /// # Arguments
    ///
    /// * `program` - Lowered [`CompiledProgram`] whose sparse and collective opcodes are tallied.
    #[allow(clippy::indexing_slicing)]
    pub fn record_subcore_and_ici_telemetry(&mut self, program: &CompiledProgram) -> u64 {
        let mut total_sparse_lookups = 0_u64;
        for (idx, b) in program.instruction_bundles.iter().enumerate() {
            if matches!(
                b.opcode,
                crate::compiler::TpuOpCode::Gather
                    | crate::compiler::TpuOpCode::DynamicGather
                    | crate::compiler::TpuOpCode::Scatter
                    | crate::compiler::TpuOpCode::SelectAndScatter
                    | crate::compiler::TpuOpCode::SparseCoreEmbeddingUpdateFused
            ) {
                let sc_idx = idx % 4;
                let sc = &mut self.sparse_cores[sc_idx];
                sc.pc = sc.pc.wrapping_add(16);
                sc.completed_lookups = sc.completed_lookups.wrapping_add(1);
                sc.busy_cycles = sc.busy_cycles.wrapping_add(24);
                sc.sregs[0] = sc.sregs[0].wrapping_add(1);
                total_sparse_lookups = total_sparse_lookups.wrapping_add(1);
                let flag_slot = (b.sync_flag_id as usize) & 255;
                self.shared_sync_flags[flag_slot] =
                    self.shared_sync_flags[flag_slot].wrapping_add(1);
            }
            if matches!(
                b.opcode,
                crate::compiler::TpuOpCode::AllReduceSumF32
                    | crate::compiler::TpuOpCode::AllGather
                    | crate::compiler::TpuOpCode::ReduceScatter
                    | crate::compiler::TpuOpCode::CollectivePermute
                    | crate::compiler::TpuOpCode::AllToAll
                    | crate::compiler::TpuOpCode::CollectiveBroadcast
                    | crate::compiler::TpuOpCode::RaggedAllToAll
                    | crate::compiler::TpuOpCode::SemaphoreSignal
                    | crate::compiler::TpuOpCode::SemaphoreWait
            ) {
                let sem_idx = idx & 63;
                self.ici_semaphores[sem_idx] = self.ici_semaphores[sem_idx].wrapping_add(2);
            }
        }
        total_sparse_lookups
    }

    /// Executes `program` across dual `TensorCore` (`tc_0`, `tc_1`) and 4 `SparseCore` (`SC0..SC3`)
    /// subcores, returning `(tc0_output_bytes, tc1_output_bytes, total_sparse_lookups)`.
    ///
    /// # Arguments
    ///
    /// * `program` - Lowered [`CompiledProgram`] to execute.
    /// * `core0_inputs` - Input byte buffers for `tc_0`.
    /// * `core1_inputs` - Input byte buffers for `tc_1`.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if VLIW bundle execution fails.
    #[allow(clippy::indexing_slicing)]
    pub fn execute_spmd_and_sparse_program(
        &mut self,
        program: &CompiledProgram,
        core0_inputs: &[Vec<u8>],
        core1_inputs: &[Vec<u8>],
    ) -> LibTpuResult<(Vec<u8>, Vec<u8>, u64)> {
        let total_sparse_lookups = self.record_subcore_and_ici_telemetry(program);

        let elem_type = program
            .output_shapes
            .first()
            .map_or(ElementType::F32, |s| s.element_type);
        let vec_a = self.tc_0.execute(program, core0_inputs.to_vec())?;
        let c1_inputs = if core1_inputs.is_empty() {
            core0_inputs.to_vec()
        } else {
            core1_inputs.to_vec()
        };
        let vec_b = self.tc_1.execute(program, c1_inputs)?;
        let mut res_a = vec_a.into_iter().next().unwrap_or_default();
        let mut res_b = vec_b.into_iter().next().unwrap_or_default();

        if program
            .instruction_bundles
            .iter()
            .any(|b| b.opcode == crate::compiler::TpuOpCode::AllReduceSumF32)
        {
            let v0 = elem_type.unpack_to_f64_vec(&res_a);
            let v1 = elem_type.unpack_to_f64_vec(&res_b);
            let summed: Vec<f64> = v0.iter().zip(v1.iter()).map(|(&a, &b)| a + b).collect();
            let packed = elem_type.pack_from_f64_slice(&summed);
            res_a.clone_from(&packed);
            res_b = packed;
        }
        self.shared_sync_flags[0] = self.shared_sync_flags[0].wrapping_add(2);
        Ok((res_a, res_b, total_sparse_lookups))
    }
}

#[cfg(test)]
#[allow(clippy::too_many_lines)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    //! Unit tests for virtual machine register execution and scratch pooling.
    use super::*;
    use crate::compiler::{
        CompiledMemoryStats, CostAnalysis, FusedElementwiseDag, FusedExternalInputStride,
        FusedMicroInstruction, FusedOperandSource, InstructionAttrs, MosaicTargetMetadata,
        PrngKeyInputMode, ProgramFormat, RngDistributionFusionAttr, TpuOpCode,
    };
    use crate::proto::{BufferAssignmentProto, HloModuleProto};
    use crate::types::{
        FusionKind, FusionRegionId, MemoryLayout, PrecisionMode, Shape, TpuGeneration,
    };

    /// Builds an infallible test [`Shape`] for `et` and `dims`.
    fn make_shape(et: ElementType, dims: &[i64]) -> Shape {
        Shape {
            element_type: et,
            dims: dims.to_vec(),
            dynamic_dims: vec![false; dims.len()],
            layout: MemoryLayout::default_tpu_tiled_for_type(dims.len(), et),
        }
    }

    /// Builds a baseline [`TpuInstructionBundle`] with default attributes.
    fn make_bundle(opcode: TpuOpCode, operands: &[usize], out: usize) -> TpuInstructionBundle {
        TpuInstructionBundle {
            pc_offset: 64,
            opcode,
            operand_slots: operands.to_vec(),
            output_slot: out,
            sync_flag_id: 0,
            attrs: InstructionAttrs::default(),
        }
    }

    /// Builds a minimal [`CompiledProgram`] wrapping `bundles`, `output_slots`, and `output_shapes`.
    fn make_program(
        bundles: Vec<TpuInstructionBundle>,
        output_slots: Vec<usize>,
        output_shapes: Vec<Shape>,
    ) -> CompiledProgram {
        let opcode = bundles.first().map_or(TpuOpCode::Identity, |b| b.opcode);
        CompiledProgram {
            name: String::from("vm_unit_test"),
            program_format: ProgramFormat::Mlir,
            format: String::from("mlir"),
            source_bytes: Vec::new(),
            mosaic_metadata: MosaicTargetMetadata::default(),
            num_replicas: 1,
            num_partitions: 1,
            opcode,
            instruction_bundles: bundles,
            output_slots,
            parameter_shapes: Vec::new(),
            output_shapes,
            parameter_shardings: Vec::new(),
            output_shardings: Vec::new(),
            explicit_parameter_shardings: Vec::new(),
            explicit_output_shardings: Vec::new(),
            global_parameter_shapes: Vec::new(),
            global_output_shapes: Vec::new(),
            parameter_memory_kinds: Vec::new(),
            output_memory_kinds: Vec::new(),
            fingerprint: String::from("00000000000000000000000000000000"),
            compile_options_bytes: Vec::new(),
            cost_analysis: CostAnalysis {
                flops: 1.0,
                transcendentals: 0.0,
                bytes_accessed: 16.0,
                optimal_seconds: 1.0e-6,
            },
            memory_stats: CompiledMemoryStats {
                generated_code_size_in_bytes: 64,
                argument_size_in_bytes: 16,
                output_size_in_bytes: 16,
                alias_size_in_bytes: 0,
                temp_size_in_bytes: 16,
            },
            hlo_module_proto: HloModuleProto::default(),
            buffer_assignment_proto: BufferAssignmentProto::default(),
            buffer_donations: Vec::new(),
            source_slab: None,
            sealed_resident_hash64: 0,
        }
    }

    /// Exercises `f32_to_bf16_bits_rne`, `ExecutionScratchPool::new`, all typed freelists, and TLS exit drop.
    #[test]
    fn test_bf16_rne_and_scratch_pool_bytes_f32_f64() {
        thread_local! {
            static COPY_TLS_SENTINEL: u32 = const { 0x5A5A_u32 };
        }
        COPY_TLS_SENTINEL.with(|&v| assert_eq!(v, 0x5A5A_u32));
        assert_eq!(f32_to_bf16_bits_rne(f32::NAN), 0x7FC0_u16);
        assert_eq!(f32_to_bf16_bits_rne(1.5_f32), 0x3FC0_u16);
        assert_eq!(f32_to_bf16_bits_rne(f32::from_bits(0x3F80_8000)), 0x3F80);
        assert_eq!(f32_to_bf16_bits_rne(f32::from_bits(0x3F81_8000)), 0x3F82);

        let mut pool = ExecutionScratchPool::new();
        let b0 = pool.take_bytes(4);
        assert!(b0.capacity() >= 4);
        pool.recycle_bytes(Vec::new());
        pool.recycle_bytes(Vec::with_capacity(MAX_SCRATCH_RETAIN_BYTES + 1));
        pool.recycle_bytes(b0);
        let b1 = pool.take_bytes(64);
        assert!(b1.capacity() >= 64);
        pool.recycle_bytes(b1);
        let b2 = pool.take_bytes(8);
        assert!(b2.capacity() >= 64);
        pool.recycle_bytes(b2);
        for _ in 0..=MAX_SCRATCH_POOL_VECS {
            pool.recycle_bytes(Vec::with_capacity(2));
        }

        let f0 = pool.take_f32(4);
        pool.recycle_f32(Vec::new());
        pool.recycle_f32(Vec::with_capacity((MAX_SCRATCH_RETAIN_BYTES / 4) + 1));
        pool.recycle_f32(f0);
        let f1 = pool.take_f32(64);
        assert!(f1.capacity() >= 64);
        pool.recycle_f32(f1);
        let f2 = pool.take_f32(8);
        pool.recycle_f32(f2);
        for _ in 0..=MAX_SCRATCH_POOL_VECS {
            pool.recycle_f32(Vec::with_capacity(2));
        }

        let d0 = pool.take_f64(4);
        pool.recycle_f64(Vec::new());
        pool.recycle_f64(Vec::with_capacity((MAX_SCRATCH_RETAIN_BYTES / 8) + 1));
        pool.recycle_f64(d0);
        let d1 = pool.take_f64(64);
        assert!(d1.capacity() >= 64);
        pool.recycle_f64(d1);
        let d2 = pool.take_f64(8);
        pool.recycle_f64(d2);
        for _ in 0..=MAX_SCRATCH_POOL_VECS {
            pool.recycle_f64(Vec::with_capacity(2));
        }
    }

    /// Exercises `ExecutionScratchPool` integer pools, `recycle_slot`, `strip_scratch`, and worker-thread TLS teardown.
    #[test]
    fn test_scratch_pool_int_lanes_strip_and_tls_worker_thread() {
        let mut pool = ExecutionScratchPool::default();

        let i0 = pool.take_i32(4);
        pool.recycle_i32(Vec::new());
        pool.recycle_i32(Vec::with_capacity((MAX_SCRATCH_RETAIN_BYTES / 4) + 1));
        pool.recycle_i32(i0);
        let i1 = pool.take_i32(64);
        assert!(i1.capacity() >= 64);
        pool.recycle_i32(i1);
        let i2 = pool.take_i32(8);
        pool.recycle_i32(i2);
        for _ in 0..=MAX_SCRATCH_POOL_VECS {
            pool.recycle_i32(Vec::with_capacity(2));
        }

        let u0 = pool.take_u32(4);
        pool.recycle_u32(Vec::new());
        pool.recycle_u32(Vec::with_capacity((MAX_SCRATCH_RETAIN_BYTES / 4) + 1));
        pool.recycle_u32(u0);
        let u1 = pool.take_u32(64);
        assert!(u1.capacity() >= 64);
        pool.recycle_u32(u1);
        let u2 = pool.take_u32(8);
        pool.recycle_u32(u2);
        for _ in 0..=MAX_SCRATCH_POOL_VECS {
            pool.recycle_u32(Vec::with_capacity(2));
        }

        let l0 = pool.take_i64(4);
        pool.recycle_i64(Vec::new());
        pool.recycle_i64(Vec::with_capacity((MAX_SCRATCH_RETAIN_BYTES / 8) + 1));
        pool.recycle_i64(l0);
        let l1 = pool.take_i64(64);
        assert!(l1.capacity() >= 64);
        pool.recycle_i64(l1);
        let l2 = pool.take_i64(8);
        pool.recycle_i64(l2);
        for _ in 0..=MAX_SCRATCH_POOL_VECS {
            pool.recycle_i64(Vec::with_capacity(2));
        }

        pool.recycle_slot(TypedRegisterSlot::Bytes(vec![1, 2]));
        pool.recycle_slot(TypedRegisterSlot::F32(vec![1.0]));
        pool.recycle_slot(TypedRegisterSlot::F64(vec![1.0]));
        pool.recycle_slot(TypedRegisterSlot::I32(vec![1]));
        pool.recycle_slot(TypedRegisterSlot::U32(vec![1]));
        pool.recycle_slot(TypedRegisterSlot::I64(vec![1]));

        pool.recycle_strip_scratch(Vec::with_capacity((MAX_SCRATCH_RETAIN_BYTES / 4) + 1));
        assert_eq!(pool.take_strip_scratch(), Vec::<f32>::new());
        pool.recycle_strip_scratch(Vec::with_capacity(16));
        assert!(pool.take_strip_scratch().capacity() >= 16);

        let worker = std::thread::spawn(|| {
            ExecutionScratchPool::with_thread_local(|tl_pool| {
                let buf = tl_pool.take_f32(8);
                tl_pool.recycle_f32(buf);
            });
            let mut vm = TpuCoreVmState::new();
            let b = make_bundle(TpuOpCode::NegF32, &[0], 1);
            let prog = make_program(vec![b], vec![1], vec![make_shape(ElementType::F32, &[1])]);
            let out = vm.execute_compiled_program(&prog, vec![1.0_f32.to_le_bytes().to_vec()], 1);
            out.len()
        });
        assert_eq!(worker.join().unwrap_or(0), 1);
    }

    /// Exercises all `TypedRegisterSlot` slice accessors, emptiness, serialization, cloning, and truthiness.
    #[test]
    fn test_typed_register_slot_accessors_serialization_and_truthiness() {
        let mut pool = ExecutionScratchPool::new();
        assert!(TypedRegisterSlot::default().is_empty());

        let slots = [
            TypedRegisterSlot::Bytes(vec![1, 2, 3, 4]),
            TypedRegisterSlot::F32(vec![1.5_f32]),
            TypedRegisterSlot::F64(vec![2.5_f64]),
            TypedRegisterSlot::I32(vec![-7_i32]),
            TypedRegisterSlot::U32(vec![9_u32]),
            TypedRegisterSlot::I64(vec![-11_i64]),
        ];
        assert_eq!(
            slots.first().map(TypedRegisterSlot::as_bytes_slice),
            Some(&[1_u8, 2, 3, 4][..])
        );
        assert_eq!(
            slots.get(1).map(TypedRegisterSlot::as_bytes_slice),
            Some(&[][..])
        );
        assert_eq!(slots.get(1).map(|s| s.as_f32_slice().len()), Some(1));
        assert_eq!(
            slots.first().map(TypedRegisterSlot::as_f32_slice),
            Some(&[][..])
        );
        assert_eq!(slots.get(2).map(|s| s.as_f64_slice().len()), Some(1));
        assert_eq!(
            slots.first().map(TypedRegisterSlot::as_f64_slice),
            Some(&[][..])
        );
        assert_eq!(
            slots.get(3).map(TypedRegisterSlot::as_i32_slice),
            Some(&[-7_i32][..])
        );
        assert_eq!(
            slots.first().map(TypedRegisterSlot::as_i32_slice),
            Some(&[][..])
        );
        assert_eq!(
            slots.get(4).map(TypedRegisterSlot::as_u32_slice),
            Some(&[9_u32][..])
        );
        assert_eq!(
            slots.first().map(TypedRegisterSlot::as_u32_slice),
            Some(&[][..])
        );
        assert_eq!(
            slots.get(5).map(TypedRegisterSlot::as_i64_slice),
            Some(&[-11_i64][..])
        );
        assert_eq!(
            slots.first().map(TypedRegisterSlot::as_i64_slice),
            Some(&[][..])
        );

        for s in &slots {
            assert!(!s.is_empty());
            assert!(s.is_truthy());
            let direct = s.to_le_bytes_vec();
            let pooled = s.to_le_bytes_pooled(&mut pool);
            assert_eq!(direct, pooled);
            let mut cloned = s.clone_pooled(&mut pool);
            assert_eq!(&cloned, s);
            cloned.ensure_bytes_in_place(&mut pool);
            cloned.ensure_bytes_in_place(&mut pool);
            assert_eq!(cloned.as_bytes_slice(), direct.as_slice());
            let consumed = s.clone().into_le_bytes_vec(&mut pool);
            assert_eq!(consumed, direct);
        }

        let zero_slots = [
            TypedRegisterSlot::Bytes(vec![0, 0]),
            TypedRegisterSlot::F32(vec![0.0]),
            TypedRegisterSlot::F64(vec![0.0]),
            TypedRegisterSlot::I32(vec![0]),
            TypedRegisterSlot::U32(vec![0]),
            TypedRegisterSlot::I64(vec![0]),
        ];
        for zs in &zero_slots {
            assert!(!zs.is_truthy());
        }
        let empty_slots = [
            TypedRegisterSlot::Bytes(Vec::new()),
            TypedRegisterSlot::F32(Vec::new()),
            TypedRegisterSlot::F64(Vec::new()),
            TypedRegisterSlot::I32(Vec::new()),
            TypedRegisterSlot::U32(Vec::new()),
            TypedRegisterSlot::I64(Vec::new()),
        ];
        for es in &empty_slots {
            assert!(es.is_empty());
            assert!(!es.is_truthy());
        }
    }

    /// Exercises every match arm and guard of `promote_to_{f32,f64,i32,u32,i64}_in_place`.
    #[test]
    fn test_typed_register_slot_promotions_all_variants_and_guards() {
        let mut pool = ExecutionScratchPool::new();

        assert!(TypedRegisterSlot::F32(vec![1.0]).promote_to_f32_in_place(&mut pool));
        assert!(TypedRegisterSlot::U32(vec![1.0_f32.to_bits()]).promote_to_f32_in_place(&mut pool));
        assert!(!TypedRegisterSlot::U32(Vec::new()).promote_to_f32_in_place(&mut pool));
        assert!(TypedRegisterSlot::I32(vec![1]).promote_to_f32_in_place(&mut pool));
        assert!(!TypedRegisterSlot::I32(Vec::new()).promote_to_f32_in_place(&mut pool));
        assert!(TypedRegisterSlot::Bytes(vec![0; 4]).promote_to_f32_in_place(&mut pool));
        assert!(!TypedRegisterSlot::Bytes(vec![0; 3]).promote_to_f32_in_place(&mut pool));
        assert!(!TypedRegisterSlot::Bytes(Vec::new()).promote_to_f32_in_place(&mut pool));
        assert!(!TypedRegisterSlot::F64(vec![1.0]).promote_to_f32_in_place(&mut pool));

        assert!(TypedRegisterSlot::F64(vec![1.0]).promote_to_f64_in_place(&mut pool));
        assert!(TypedRegisterSlot::I64(vec![1]).promote_to_f64_in_place(&mut pool));
        assert!(!TypedRegisterSlot::I64(Vec::new()).promote_to_f64_in_place(&mut pool));
        assert!(TypedRegisterSlot::Bytes(vec![0; 8]).promote_to_f64_in_place(&mut pool));
        assert!(!TypedRegisterSlot::Bytes(vec![0; 5]).promote_to_f64_in_place(&mut pool));
        assert!(!TypedRegisterSlot::Bytes(Vec::new()).promote_to_f64_in_place(&mut pool));
        assert!(!TypedRegisterSlot::F32(vec![1.0]).promote_to_f64_in_place(&mut pool));

        assert!(TypedRegisterSlot::I32(vec![1]).promote_to_i32_in_place(&mut pool));
        assert!(TypedRegisterSlot::U32(vec![7]).promote_to_i32_in_place(&mut pool));
        assert!(!TypedRegisterSlot::U32(Vec::new()).promote_to_i32_in_place(&mut pool));
        assert!(TypedRegisterSlot::F32(vec![1.0]).promote_to_i32_in_place(&mut pool));
        assert!(!TypedRegisterSlot::F32(Vec::new()).promote_to_i32_in_place(&mut pool));
        assert!(TypedRegisterSlot::Bytes(vec![0; 4]).promote_to_i32_in_place(&mut pool));
        assert!(!TypedRegisterSlot::Bytes(vec![0; 3]).promote_to_i32_in_place(&mut pool));
        assert!(!TypedRegisterSlot::Bytes(Vec::new()).promote_to_i32_in_place(&mut pool));
        assert!(!TypedRegisterSlot::I64(vec![1]).promote_to_i32_in_place(&mut pool));

        assert!(TypedRegisterSlot::U32(vec![1]).promote_to_u32_in_place(&mut pool));
        assert!(TypedRegisterSlot::I32(vec![7]).promote_to_u32_in_place(&mut pool));
        assert!(!TypedRegisterSlot::I32(Vec::new()).promote_to_u32_in_place(&mut pool));
        assert!(TypedRegisterSlot::F32(vec![1.0]).promote_to_u32_in_place(&mut pool));
        assert!(!TypedRegisterSlot::F32(Vec::new()).promote_to_u32_in_place(&mut pool));
        assert!(TypedRegisterSlot::Bytes(vec![0; 4]).promote_to_u32_in_place(&mut pool));
        assert!(!TypedRegisterSlot::Bytes(vec![0; 3]).promote_to_u32_in_place(&mut pool));
        assert!(!TypedRegisterSlot::Bytes(Vec::new()).promote_to_u32_in_place(&mut pool));
        assert!(!TypedRegisterSlot::F64(vec![1.0]).promote_to_u32_in_place(&mut pool));

        assert!(TypedRegisterSlot::I64(vec![1]).promote_to_i64_in_place(&mut pool));
        assert!(TypedRegisterSlot::F64(vec![1.0]).promote_to_i64_in_place(&mut pool));
        assert!(!TypedRegisterSlot::F64(Vec::new()).promote_to_i64_in_place(&mut pool));
        assert!(TypedRegisterSlot::Bytes(vec![0; 8]).promote_to_i64_in_place(&mut pool));
        assert!(!TypedRegisterSlot::Bytes(vec![0; 5]).promote_to_i64_in_place(&mut pool));
        assert!(!TypedRegisterSlot::Bytes(Vec::new()).promote_to_i64_in_place(&mut pool));
        assert!(!TypedRegisterSlot::U32(vec![1]).promote_to_i64_in_place(&mut pool));
    }

    /// Exercises `store_typed_slot`, `read_typed_reg_u32_word`, `typed_reg_is_64bit_seed`, and `decode_prng_key_typed`.
    #[test]
    fn test_store_typed_slot_and_prng_seed_word_helpers() {
        let mut pool = ExecutionScratchPool::new();
        let mut regs = vec![TypedRegisterSlot::default()];
        TpuCoreVmState::store_typed_slot(&mut regs, 0, TypedRegisterSlot::U32(vec![42]), &mut pool);
        TpuCoreVmState::store_typed_slot(&mut regs, 9, TypedRegisterSlot::U32(vec![99]), &mut pool);
        assert_eq!(
            regs.first().map(TypedRegisterSlot::as_u32_slice),
            Some(&[42_u32][..])
        );

        assert_eq!(
            TpuCoreVmState::read_typed_reg_u32_word(&TypedRegisterSlot::U32(vec![7]), 0),
            7
        );
        assert_eq!(
            TpuCoreVmState::read_typed_reg_u32_word(&TypedRegisterSlot::I32(vec![5]), 0),
            5
        );
        assert_eq!(
            TpuCoreVmState::read_typed_reg_u32_word(&TypedRegisterSlot::F32(vec![1.0]), 0),
            1.0_f32.to_bits()
        );
        let i64_slot = TypedRegisterSlot::I64(vec![0x0000_0002_0000_0001_i64]);
        assert_eq!(TpuCoreVmState::read_typed_reg_u32_word(&i64_slot, 0), 1);
        assert_eq!(TpuCoreVmState::read_typed_reg_u32_word(&i64_slot, 1), 2);
        let f64_slot = TypedRegisterSlot::F64(vec![f64::from_bits(0x0000_0004_0000_0003)]);
        assert_eq!(TpuCoreVmState::read_typed_reg_u32_word(&f64_slot, 0), 3);
        assert_eq!(TpuCoreVmState::read_typed_reg_u32_word(&f64_slot, 1), 4);
        assert_eq!(
            TpuCoreVmState::read_typed_reg_u32_word(&TypedRegisterSlot::Bytes(vec![9, 0, 0, 0]), 0),
            9
        );
        assert_eq!(
            TpuCoreVmState::read_typed_reg_u32_word(&TypedRegisterSlot::Bytes(vec![1, 2]), 0),
            0
        );

        assert!(TpuCoreVmState::typed_reg_is_64bit_seed(&i64_slot));
        assert!(!TpuCoreVmState::typed_reg_is_64bit_seed(
            &TypedRegisterSlot::I64(Vec::new())
        ));
        assert!(TpuCoreVmState::typed_reg_is_64bit_seed(&f64_slot));
        assert!(TpuCoreVmState::typed_reg_is_64bit_seed(
            &TypedRegisterSlot::Bytes(vec![0; 8])
        ));
        assert!(TpuCoreVmState::typed_reg_is_64bit_seed(
            &TypedRegisterSlot::U32(vec![1, 2])
        ));
        assert!(TpuCoreVmState::typed_reg_is_64bit_seed(
            &TypedRegisterSlot::I32(vec![1, 2])
        ));
        assert!(TpuCoreVmState::typed_reg_is_64bit_seed(
            &TypedRegisterSlot::F32(vec![1.0, 2.0])
        ));

        let prng_regs = vec![
            i64_slot,
            TypedRegisterSlot::U32(vec![11]),
            TypedRegisterSlot::U32(vec![10, 20]),
        ];
        assert_eq!(
            TpuCoreVmState::decode_prng_key_typed(PrngKeyInputMode::ScalarSeed, &[0], &prng_regs),
            [2, 1]
        );
        assert_eq!(
            TpuCoreVmState::decode_prng_key_typed(PrngKeyInputMode::ScalarSeed, &[1], &prng_regs),
            [0, 11]
        );
        assert_eq!(
            TpuCoreVmState::decode_prng_key_typed(
                PrngKeyInputMode::PackedKey2xU32,
                &[2],
                &prng_regs
            ),
            [10, 20]
        );
        assert_eq!(
            TpuCoreVmState::decode_prng_key_typed(
                PrngKeyInputMode::SplitKeyWords,
                &[1, 2],
                &prng_regs
            ),
            [11, 10]
        );
    }

    /// Exercises all distribution arms and dynamic/constant bounds in `try_step_threefry_fused_typed`.
    #[test]
    fn test_try_step_threefry_fused_typed_all_distributions() {
        let mut vm = TpuCoreVmState::new();
        let mut pool = ExecutionScratchPool::new();
        let mut regs = vec![
            TypedRegisterSlot::U32(vec![7, 9]),
            TypedRegisterSlot::F32(vec![-2.0_f32]),
            TypedRegisterSlot::F32(vec![5.0_f32]),
            TypedRegisterSlot::I32(vec![10]),
            TypedRegisterSlot::I32(vec![20]),
            TypedRegisterSlot::default(),
        ];

        let b_def1 = make_bundle(TpuOpCode::Threefry2x32Fused, &[0], 5);
        assert!(vm.try_step_threefry_fused_typed(&b_def1, &mut regs, &mut pool));

        let mut b_def2 = make_bundle(TpuOpCode::Threefry2x32Fused, &[0, 3], 5);
        b_def2.attrs.output_shape = Some(make_shape(ElementType::U32, &[4]));
        assert!(vm.try_step_threefry_fused_typed(&b_def2, &mut regs, &mut pool));

        for attr in [
            RngDistributionFusionAttr::RawBits {
                key_mode: PrngKeyInputMode::PackedKey2xU32,
                half_lanes: 2,
                output_elems: 3,
                iota_counters: true,
            },
            RngDistributionFusionAttr::KeySplit {
                key_mode: PrngKeyInputMode::PackedKey2xU32,
                num_keys: 2,
                convert_to_f32: true,
            },
            RngDistributionFusionAttr::KeySplit {
                key_mode: PrngKeyInputMode::PackedKey2xU32,
                num_keys: 2,
                convert_to_f32: false,
            },
            RngDistributionFusionAttr::UniformF32 {
                key_mode: PrngKeyInputMode::PackedKey2xU32,
                half_lanes: 2,
                output_elems: 4,
                iota_counters: true,
                mantissa_shift: 9,
                const_minval_bits: Some(0.0_f32.to_bits()),
                const_maxval_bits: Some(1.0_f32.to_bits()),
            },
            RngDistributionFusionAttr::UniformF32 {
                key_mode: PrngKeyInputMode::PackedKey2xU32,
                half_lanes: 2,
                output_elems: 4,
                iota_counters: true,
                mantissa_shift: 9,
                const_minval_bits: None,
                const_maxval_bits: None,
            },
            RngDistributionFusionAttr::NormalF32 {
                key_mode: PrngKeyInputMode::PackedKey2xU32,
                half_lanes: 2,
                output_elems: 4,
                iota_counters: true,
            },
            RngDistributionFusionAttr::RandIntI32 {
                key_mode: PrngKeyInputMode::PackedKey2xU32,
                half_lanes: 2,
                output_elems: 4,
                const_minval: Some(1),
                const_maxval: Some(9),
            },
            RngDistributionFusionAttr::RandIntI32 {
                key_mode: PrngKeyInputMode::PackedKey2xU32,
                half_lanes: 2,
                output_elems: 4,
                const_minval: None,
                const_maxval: None,
            },
            RngDistributionFusionAttr::Philox4x32 {
                key_mode: PrngKeyInputMode::PackedKey2xU32,
                output_elems: 5,
            },
        ] {
            let ops = if matches!(attr, RngDistributionFusionAttr::RandIntI32 { .. }) {
                vec![0, 3, 4]
            } else {
                vec![0, 1, 2]
            };
            let mut b = make_bundle(TpuOpCode::Threefry2x32Fused, &ops, 5);
            b.attrs.prng_fusion = Some(attr);
            assert!(vm.try_step_threefry_fused_typed(&b, &mut regs, &mut pool));
        }

        let mut b_unavail = make_bundle(TpuOpCode::Threefry2x32Fused, &[0], 5);
        b_unavail.attrs.prng_fusion = Some(RngDistributionFusionAttr::RawBits {
            key_mode: PrngKeyInputMode::ScalarSeed,
            half_lanes: 2,
            output_elems: 4,
            iota_counters: false,
        });
        assert!(!vm.try_step_threefry_fused_typed(&b_unavail, &mut regs, &mut pool));
    }

    /// Exercises `Iota`, 1D/2D `Concatenate`, and 2D `Pad` fast-paths and all guard rejections.
    #[test]
    fn test_typed_iota_concatenate_1d_2d_and_pad_2d() {
        let mut vm = TpuCoreVmState::new();
        let mut pool = ExecutionScratchPool::new();
        let mut regs = vec![
            TypedRegisterSlot::U32(vec![1, 2]),
            TypedRegisterSlot::I32(vec![-1, 2]),
            TypedRegisterSlot::F32(vec![1.0, 2.0, 3.0, 4.0]),
            TypedRegisterSlot::F32(vec![9.0]),
            TypedRegisterSlot::F64(vec![1.0]),
            TypedRegisterSlot::default(),
        ];

        let b_iota_none = make_bundle(TpuOpCode::Iota, &[], 5);
        assert!(!vm.try_step_typed_convert_or_shape(
            &b_iota_none,
            ElementType::F32,
            ElementType::F32,
            &mut regs,
            &mut pool
        ));
        let mut b_iota_2d = make_bundle(TpuOpCode::Iota, &[], 5);
        b_iota_2d.attrs.output_shape = Some(make_shape(ElementType::F32, &[2, 2]));
        assert!(!vm.try_step_typed_convert_or_shape(
            &b_iota_2d,
            ElementType::F32,
            ElementType::F32,
            &mut regs,
            &mut pool
        ));
        for (et, ok) in [
            (ElementType::U32, true),
            (ElementType::S32, true),
            (ElementType::F32, true),
            (ElementType::F64, false),
        ] {
            let mut b = make_bundle(TpuOpCode::Iota, &[], 5);
            b.attrs.output_shape = Some(make_shape(et, &[4]));
            assert_eq!(
                vm.try_step_typed_convert_or_shape(&b, et, et, &mut regs, &mut pool),
                ok
            );
        }

        let b_cat_empty = make_bundle(TpuOpCode::Concatenate, &[], 5);
        assert!(!vm.try_step_typed_convert_or_shape(
            &b_cat_empty,
            ElementType::F32,
            ElementType::F32,
            &mut regs,
            &mut pool
        ));
        let mut b_cat_oob = make_bundle(TpuOpCode::Concatenate, &[99], 5);
        b_cat_oob.attrs.output_shape = Some(make_shape(ElementType::F32, &[2]));
        assert!(!vm.try_step_typed_convert_or_shape(
            &b_cat_oob,
            ElementType::F32,
            ElementType::F32,
            &mut regs,
            &mut pool
        ));
        for (et, slot, bad_slot, ok) in [
            (ElementType::U32, 0, 4, true),
            (ElementType::S32, 1, 4, true),
            (ElementType::F32, 2, 4, true),
            (ElementType::F64, 4, 4, false),
        ] {
            let mut b = make_bundle(TpuOpCode::Concatenate, &[slot, slot], 5);
            b.attrs.output_shape = Some(make_shape(et, &[4]));
            assert_eq!(
                vm.try_step_typed_convert_or_shape(&b, et, et, &mut regs, &mut pool),
                ok
            );
            let mut b_fail = make_bundle(TpuOpCode::Concatenate, &[bad_slot], 5);
            b_fail.attrs.output_shape = Some(make_shape(et, &[1]));
            assert!(!vm.try_step_typed_convert_or_shape(&b_fail, et, et, &mut regs, &mut pool));
        }

        let mut b_c2 = make_bundle(TpuOpCode::Concatenate, &[2, 2], 5);
        b_c2.attrs.input_shapes = vec![
            make_shape(ElementType::F32, &[2, 2]),
            make_shape(ElementType::F32, &[2, 2]),
        ];
        b_c2.attrs.output_shape = Some(make_shape(ElementType::F32, &[4, 2]));
        assert!(!vm.try_step_typed_convert_or_shape(
            &b_c2,
            ElementType::S32,
            ElementType::S32,
            &mut regs,
            &mut pool
        ));
        assert!(vm.try_step_typed_convert_or_shape(
            &b_c2,
            ElementType::F32,
            ElementType::F32,
            &mut regs,
            &mut pool
        ));
        b_c2.attrs.concat_dim = 1;
        b_c2.attrs.output_shape = Some(make_shape(ElementType::F32, &[2, 4]));
        assert!(vm.try_step_typed_convert_or_shape(
            &b_c2,
            ElementType::F32,
            ElementType::F32,
            &mut regs,
            &mut pool
        ));
        b_c2.attrs.concat_dim = 2;
        assert!(!vm.try_step_typed_convert_or_shape(
            &b_c2,
            ElementType::F32,
            ElementType::F32,
            &mut regs,
            &mut pool
        ));
        let mut b_c2_short = make_bundle(TpuOpCode::Concatenate, &[3, 2], 5);
        b_c2_short.attrs.concat_dim = 1;
        b_c2_short.attrs.input_shapes = vec![
            make_shape(ElementType::F32, &[2, 2]),
            make_shape(ElementType::F32, &[2, 2]),
        ];
        b_c2_short.attrs.output_shape = Some(make_shape(ElementType::F32, &[2, 4]));
        assert!(!vm.try_step_typed_convert_or_shape(
            &b_c2_short,
            ElementType::F32,
            ElementType::F32,
            &mut regs,
            &mut pool
        ));
        let mut b_c2_bad = b_c2.clone();
        b_c2_bad.operand_slots = vec![4, 2];
        b_c2_bad.attrs.concat_dim = 0;
        assert!(!vm.try_step_typed_convert_or_shape(
            &b_c2_bad,
            ElementType::F32,
            ElementType::F32,
            &mut regs,
            &mut pool
        ));
    }

    /// Exercises 2D `Concatenate` remaining guard branches and all 2D `Pad` branches.
    #[test]
    fn test_typed_cat2d_guards_and_pad_2d_all_branches() {
        let mut vm = TpuCoreVmState::new();
        let mut pool = ExecutionScratchPool::new();
        let mut regs = vec![
            TypedRegisterSlot::F32(vec![1.0, 2.0, 3.0, 4.0]),
            TypedRegisterSlot::F32(vec![0.5]),
            TypedRegisterSlot::F64(vec![1.0]),
            TypedRegisterSlot::default(),
        ];

        let mut c_empty = make_bundle(TpuOpCode::Concatenate, &[], 3);
        c_empty.attrs.concat_dim = 1;
        assert!(!vm.try_step_typed_convert_or_shape(
            &c_empty,
            ElementType::F32,
            ElementType::F32,
            &mut regs,
            &mut pool
        ));
        let mut c_no_out = make_bundle(TpuOpCode::Concatenate, &[0], 3);
        c_no_out.attrs.concat_dim = 1;
        assert!(!vm.try_step_typed_convert_or_shape(
            &c_no_out,
            ElementType::F32,
            ElementType::F32,
            &mut regs,
            &mut pool
        ));
        let mut c_3d = c_no_out.clone();
        c_3d.attrs.output_shape = Some(make_shape(ElementType::F32, &[1, 2, 2]));
        assert!(!vm.try_step_typed_convert_or_shape(
            &c_3d,
            ElementType::F32,
            ElementType::F32,
            &mut regs,
            &mut pool
        ));
        let mut c_mis = c_no_out.clone();
        c_mis.attrs.output_shape = Some(make_shape(ElementType::F32, &[2, 2]));
        assert!(!vm.try_step_typed_convert_or_shape(
            &c_mis,
            ElementType::F32,
            ElementType::F32,
            &mut regs,
            &mut pool
        ));
        let mut c_oob = c_mis;
        c_oob.operand_slots = vec![99];
        c_oob.attrs.input_shapes = vec![make_shape(ElementType::F32, &[2, 2])];
        assert!(!vm.try_step_typed_convert_or_shape(
            &c_oob,
            ElementType::F32,
            ElementType::F32,
            &mut regs,
            &mut pool
        ));

        let mut pad = make_bundle(TpuOpCode::Pad, &[0, 1], 3);
        pad.attrs.input_shapes = vec![make_shape(ElementType::F32, &[2, 2])];
        pad.attrs.output_shape = Some(make_shape(ElementType::F32, &[4, 4]));
        pad.attrs.pad_edge_low = vec![1, 1];
        pad.attrs.pad_interior = vec![0, 0];
        assert!(!vm.try_step_typed_convert_or_shape(
            &pad,
            ElementType::S32,
            ElementType::F32,
            &mut regs,
            &mut pool
        ));
        assert!(!vm.try_step_typed_convert_or_shape(
            &pad,
            ElementType::F32,
            ElementType::S32,
            &mut regs,
            &mut pool
        ));
        assert!(vm.try_step_typed_convert_or_shape(
            &pad,
            ElementType::F32,
            ElementType::F32,
            &mut regs,
            &mut pool
        ));

        let mut pad_hi_r = pad.clone();
        pad_hi_r.attrs.pad_edge_low = vec![10, 0];
        assert!(vm.try_step_typed_convert_or_shape(
            &pad_hi_r,
            ElementType::F32,
            ElementType::F32,
            &mut regs,
            &mut pool
        ));
        let mut pad_hi_c = pad.clone();
        pad_hi_c.attrs.pad_edge_low = vec![0, 20];
        assert!(vm.try_step_typed_convert_or_shape(
            &pad_hi_c,
            ElementType::F32,
            ElementType::F32,
            &mut regs,
            &mut pool
        ));

        let mut p1 = pad.clone();
        p1.operand_slots = vec![0];
        assert!(!vm.try_step_typed_convert_or_shape(
            &p1,
            ElementType::F32,
            ElementType::F32,
            &mut regs,
            &mut pool
        ));
        let mut p2 = pad.clone();
        p2.attrs.output_shape = None;
        assert!(!vm.try_step_typed_convert_or_shape(
            &p2,
            ElementType::F32,
            ElementType::F32,
            &mut regs,
            &mut pool
        ));
        let mut p3 = pad.clone();
        p3.attrs.input_shapes = vec![make_shape(ElementType::F32, &[4])];
        assert!(!vm.try_step_typed_convert_or_shape(
            &p3,
            ElementType::F32,
            ElementType::F32,
            &mut regs,
            &mut pool
        ));
        let mut p4 = pad.clone();
        p4.attrs.output_shape = Some(make_shape(ElementType::F32, &[16]));
        assert!(!vm.try_step_typed_convert_or_shape(
            &p4,
            ElementType::F32,
            ElementType::F32,
            &mut regs,
            &mut pool
        ));
        let mut p5 = pad.clone();
        p5.attrs.pad_interior = vec![1, 0];
        assert!(!vm.try_step_typed_convert_or_shape(
            &p5,
            ElementType::F32,
            ElementType::F32,
            &mut regs,
            &mut pool
        ));
        for ops in [[99, 1], [0, 99], [2, 1], [0, 2]] {
            let mut px = pad.clone();
            px.operand_slots = ops.to_vec();
            assert!(!vm.try_step_typed_convert_or_shape(
                &px,
                ElementType::F32,
                ElementType::F32,
                &mut regs,
                &mut pool
            ));
        }
    }

    /// Exercises `BitcastConvert`, `Convert`, `Transpose`, and scalar `BroadcastInDim` typed fast-paths.
    #[test]
    fn test_typed_bitcast_convert_transpose_and_scalar_broadcast() {
        let mut vm = TpuCoreVmState::new();
        let mut pool = ExecutionScratchPool::new();
        let mut regs = vec![
            TypedRegisterSlot::U32(vec![3, 4]),
            TypedRegisterSlot::I32(vec![-3, 4]),
            TypedRegisterSlot::F32(vec![1.5, 2.5, 3.5, 4.5]),
            TypedRegisterSlot::Bytes(vec![0, 1]),
            TypedRegisterSlot::Bytes(vec![1, 2, 3]),
            TypedRegisterSlot::default(),
        ];

        let oob = make_bundle(TpuOpCode::BitcastConvert, &[99], 5);
        assert!(!vm.try_step_typed_convert_or_shape(
            &oob,
            ElementType::F32,
            ElementType::U32,
            &mut regs,
            &mut pool
        ));

        let bc = make_bundle(TpuOpCode::BitcastConvert, &[2], 5);
        assert!(!vm.try_step_typed_convert_or_shape(
            &bc,
            ElementType::F64,
            ElementType::F32,
            &mut regs,
            &mut pool
        ));
        assert!(!vm.try_step_typed_convert_or_shape(
            &bc,
            ElementType::F32,
            ElementType::F64,
            &mut regs,
            &mut pool
        ));
        for out_et in [ElementType::F32, ElementType::U32, ElementType::S32] {
            assert!(vm.try_step_typed_convert_or_shape(
                &bc,
                ElementType::F32,
                out_et,
                &mut regs,
                &mut pool
            ));
        }
        let bc_bad = make_bundle(TpuOpCode::BitcastConvert, &[4], 5);
        assert!(!vm.try_step_typed_convert_or_shape(
            &bc_bad,
            ElementType::F32,
            ElementType::U32,
            &mut regs,
            &mut pool
        ));

        for (slot, in_et, out_et) in [
            (0, ElementType::U32, ElementType::F32),
            (1, ElementType::S32, ElementType::F32),
            (2, ElementType::F32, ElementType::S32),
            (2, ElementType::F32, ElementType::U32),
            (0, ElementType::U32, ElementType::S32),
            (1, ElementType::S32, ElementType::U32),
            (3, ElementType::Pred, ElementType::F32),
            (3, ElementType::Pred, ElementType::S32),
            (3, ElementType::Pred, ElementType::U32),
        ] {
            let cv = make_bundle(TpuOpCode::Convert, &[slot], 5);
            assert!(vm.try_step_typed_convert_or_shape(&cv, in_et, out_et, &mut regs, &mut pool));
            if in_et != ElementType::Pred {
                let cv_bad = make_bundle(TpuOpCode::Convert, &[4], 5);
                assert!(
                    !vm.try_step_typed_convert_or_shape(
                        &cv_bad, in_et, out_et, &mut regs, &mut pool
                    )
                );
            }
        }
        let cv_unsup = make_bundle(TpuOpCode::Convert, &[0], 5);
        assert!(!vm.try_step_typed_convert_or_shape(
            &cv_unsup,
            ElementType::F64,
            ElementType::F32,
            &mut regs,
            &mut pool
        ));

        let mut tr = make_bundle(TpuOpCode::Transpose, &[2], 5);
        assert!(!vm.try_step_typed_convert_or_shape(
            &tr,
            ElementType::S32,
            ElementType::F32,
            &mut regs,
            &mut pool
        ));
        assert!(!vm.try_step_typed_convert_or_shape(
            &tr,
            ElementType::F32,
            ElementType::S32,
            &mut regs,
            &mut pool
        ));
        assert!(!vm.try_step_typed_convert_or_shape(
            &tr,
            ElementType::F32,
            ElementType::F32,
            &mut regs,
            &mut pool
        ));
        tr.attrs.input_shapes = vec![make_shape(ElementType::F32, &[4])];
        assert!(!vm.try_step_typed_convert_or_shape(
            &tr,
            ElementType::F32,
            ElementType::F32,
            &mut regs,
            &mut pool
        ));
        tr.attrs.input_shapes = vec![make_shape(ElementType::F32, &[2, 2])];
        tr.attrs.permutation = vec![1, 0];
        assert!(vm.try_step_typed_convert_or_shape(
            &tr,
            ElementType::F32,
            ElementType::F32,
            &mut regs,
            &mut pool
        ));
        tr.attrs.input_shapes = vec![make_shape(ElementType::F32, &[3, 3])];
        assert!(!vm.try_step_typed_convert_or_shape(
            &tr,
            ElementType::F32,
            ElementType::F32,
            &mut regs,
            &mut pool
        ));
        tr.operand_slots = vec![4];
        assert!(!vm.try_step_typed_convert_or_shape(
            &tr,
            ElementType::F32,
            ElementType::F32,
            &mut regs,
            &mut pool
        ));

        for (slot, et, ok) in [
            (2, ElementType::F32, true),
            (0, ElementType::U32, true),
            (1, ElementType::S32, true),
            (3, ElementType::Pred, true),
            (0, ElementType::F64, false),
            (4, ElementType::F32, false),
            (4, ElementType::U32, false),
            (4, ElementType::S32, false),
        ] {
            let mut br = make_bundle(TpuOpCode::BroadcastInDim, &[slot], 5);
            br.attrs.input_shapes = vec![make_shape(et, &[1])];
            br.attrs.output_shape = Some(make_shape(et, &[4]));
            assert_eq!(
                vm.try_step_typed_convert_or_shape(&br, et, et, &mut regs, &mut pool),
                ok
            );
        }
    }

    /// Exercises 2D row/column `BroadcastInDim` and 1D/2D `Slice` typed fast-paths and guards.
    #[test]
    fn test_typed_broadcast_2d_row_col_and_slice_1d_2d() {
        let mut vm = TpuCoreVmState::new();
        let mut pool = ExecutionScratchPool::new();
        let mut regs = vec![
            TypedRegisterSlot::F32(vec![1.0, 2.0]),
            TypedRegisterSlot::F32(vec![10.0, 20.0, 30.0]),
            TypedRegisterSlot::F32(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]),
            TypedRegisterSlot::U32(vec![10, 20, 30, 40]),
            TypedRegisterSlot::I32(vec![-1, -2, -3, -4]),
            TypedRegisterSlot::Bytes(vec![1, 2, 3]),
            TypedRegisterSlot::default(),
        ];

        let br_mis = make_bundle(TpuOpCode::BroadcastInDim, &[0], 6);
        assert!(!vm.try_step_typed_convert_or_shape(
            &br_mis,
            ElementType::F32,
            ElementType::S32,
            &mut regs,
            &mut pool
        ));
        assert!(!vm.try_step_typed_convert_or_shape(
            &br_mis,
            ElementType::F32,
            ElementType::F32,
            &mut regs,
            &mut pool
        ));

        for (slot, in_dims, out_dims, bdims, et, ok) in [
            (
                0,
                &[2_i64][..],
                &[2_i64, 3][..],
                &[0_usize][..],
                ElementType::F32,
                true,
            ),
            (1, &[2][..], &[2, 3][..], &[0][..], ElementType::F32, false),
            (
                0,
                &[2, 1][..],
                &[2, 3][..],
                &[0, 1][..],
                ElementType::F32,
                true,
            ),
            (
                0,
                &[2, 1][..],
                &[2, 3][..],
                &[1, 0][..],
                ElementType::F32,
                false,
            ),
            (
                0,
                &[3, 1][..],
                &[2, 3][..],
                &[0, 1][..],
                ElementType::F32,
                false,
            ),
            (
                0,
                &[2, 2][..],
                &[2, 3][..],
                &[0, 1][..],
                ElementType::F32,
                false,
            ),
            (
                1,
                &[2, 1][..],
                &[2, 3][..],
                &[0, 1][..],
                ElementType::F32,
                false,
            ),
            (1, &[3][..], &[2, 3][..], &[1][..], ElementType::F32, true),
            (
                1,
                &[1, 3][..],
                &[2, 3][..],
                &[0, 1][..],
                ElementType::F32,
                true,
            ),
            (
                1,
                &[1, 2][..],
                &[2, 3][..],
                &[0, 1][..],
                ElementType::F32,
                false,
            ),
            (
                0,
                &[1, 3][..],
                &[2, 3][..],
                &[0, 1][..],
                ElementType::F32,
                false,
            ),
            (3, &[2][..], &[2, 3][..], &[0][..], ElementType::U32, false),
            (5, &[2][..], &[2, 3][..], &[0][..], ElementType::F32, false),
        ] {
            let mut br = make_bundle(TpuOpCode::BroadcastInDim, &[slot], 6);
            br.attrs.input_shapes = vec![make_shape(et, in_dims)];
            br.attrs.output_shape = Some(make_shape(et, out_dims));
            br.attrs.broadcast_dims = bdims.to_vec();
            assert_eq!(
                vm.try_step_typed_convert_or_shape(&br, et, et, &mut regs, &mut pool),
                ok
            );
        }

        let mut sl2 = make_bundle(TpuOpCode::Slice, &[2], 6);
        sl2.attrs.input_shapes = vec![make_shape(ElementType::F32, &[2, 3])];
        sl2.attrs.slice_starts = vec![0, 1];
        sl2.attrs.slice_limits = vec![2, 3];
        sl2.attrs.slice_strides = vec![1, 1];
        assert!(!vm.try_step_typed_convert_or_shape(
            &sl2,
            ElementType::S32,
            ElementType::F32,
            &mut regs,
            &mut pool
        ));
        assert!(!vm.try_step_typed_convert_or_shape(
            &sl2,
            ElementType::F32,
            ElementType::S32,
            &mut regs,
            &mut pool
        ));
        assert!(vm.try_step_typed_convert_or_shape(
            &sl2,
            ElementType::F32,
            ElementType::F32,
            &mut regs,
            &mut pool
        ));
        let mut sl2_short = sl2.clone();
        sl2_short.operand_slots = vec![0];
        assert!(vm.try_step_typed_convert_or_shape(
            &sl2_short,
            ElementType::F32,
            ElementType::F32,
            &mut regs,
            &mut pool
        ));
        let mut sl2_bad = sl2.clone();
        sl2_bad.attrs.slice_limits = vec![2];
        assert!(!vm.try_step_typed_convert_or_shape(
            &sl2_bad,
            ElementType::F32,
            ElementType::F32,
            &mut regs,
            &mut pool
        ));
        let mut sl2_str = sl2.clone();
        sl2_str.attrs.slice_strides = vec![1, 2];
        assert!(!vm.try_step_typed_convert_or_shape(
            &sl2_str,
            ElementType::F32,
            ElementType::F32,
            &mut regs,
            &mut pool
        ));
        let mut sl2_no_in = sl2.clone();
        sl2_no_in.attrs.input_shapes.clear();
        assert!(!vm.try_step_typed_convert_or_shape(
            &sl2_no_in,
            ElementType::F32,
            ElementType::F32,
            &mut regs,
            &mut pool
        ));
        let mut sl2_1d = sl2.clone();
        sl2_1d.attrs.input_shapes = vec![make_shape(ElementType::F32, &[6])];
        assert!(!vm.try_step_typed_convert_or_shape(
            &sl2_1d,
            ElementType::F32,
            ElementType::F32,
            &mut regs,
            &mut pool
        ));
        let mut sl2_np = sl2;
        sl2_np.operand_slots = vec![5];
        assert!(!vm.try_step_typed_convert_or_shape(
            &sl2_np,
            ElementType::F32,
            ElementType::F32,
            &mut regs,
            &mut pool
        ));

        for (slot, et, ok) in [
            (3, ElementType::U32, true),
            (4, ElementType::S32, true),
            (2, ElementType::F32, true),
            (5, ElementType::U32, false),
            (5, ElementType::S32, false),
            (5, ElementType::F32, false),
            (2, ElementType::F64, false),
        ] {
            let mut sl1 = make_bundle(TpuOpCode::Slice, &[slot], 6);
            sl1.attrs.slice_starts = vec![1];
            sl1.attrs.slice_limits = vec![3];
            assert_eq!(
                vm.try_step_typed_convert_or_shape(&sl1, et, et, &mut regs, &mut pool),
                ok
            );
        }
        let mut sl1_g = make_bundle(TpuOpCode::Slice, &[2], 6);
        assert!(!vm.try_step_typed_convert_or_shape(
            &sl1_g,
            ElementType::F32,
            ElementType::S32,
            &mut regs,
            &mut pool
        ));
        sl1_g.attrs.slice_starts = vec![0];
        assert!(!vm.try_step_typed_convert_or_shape(
            &sl1_g,
            ElementType::F32,
            ElementType::F32,
            &mut regs,
            &mut pool
        ));
        sl1_g.attrs.slice_limits = vec![1];
        sl1_g.attrs.input_shapes = vec![make_shape(ElementType::F32, &[2, 3])];
        assert!(!vm.try_step_typed_convert_or_shape(
            &sl1_g,
            ElementType::F32,
            ElementType::F32,
            &mut regs,
            &mut pool
        ));

        let mut br_3d = make_bundle(TpuOpCode::BroadcastInDim, &[0], 6);
        br_3d.attrs.input_shapes = vec![make_shape(ElementType::F32, &[2])];
        br_3d.attrs.output_shape = Some(make_shape(ElementType::F32, &[2, 3, 4]));
        assert!(!vm.try_step_typed_convert_or_shape(
            &br_3d,
            ElementType::F32,
            ElementType::F32,
            &mut regs,
            &mut pool
        ));
    }

    /// Exercises `try_step_typed_unary_ext` (`F32`, `F64`, `U32`, `S32`) and `try_step_typed_bundle` 1-operand math.
    #[test]
    fn test_typed_unary_ext_and_f32_math_all_ops() {
        let mut vm = TpuCoreVmState::new();
        let mut pool = ExecutionScratchPool::new();
        let mut regs = vec![
            TypedRegisterSlot::F32(vec![0.25, 0.5]),
            TypedRegisterSlot::F64(vec![0.25, 0.5]),
            TypedRegisterSlot::U32(vec![0, 7]),
            TypedRegisterSlot::I32(vec![-5, 7]),
            TypedRegisterSlot::Bytes(vec![1, 2, 3]),
            TypedRegisterSlot::default(),
        ];

        let id_b = make_bundle(TpuOpCode::Identity, &[0], 5);
        assert!(vm.try_step_typed_unary_ext(&id_b, ElementType::F32, 0, &mut regs, &mut pool));
        assert!(!vm.try_step_typed_unary_ext(&id_b, ElementType::Pred, 0, &mut regs, &mut pool));

        for op in [
            TpuOpCode::Sine,
            TpuOpCode::Cosine,
            TpuOpCode::Asin,
            TpuOpCode::Acos,
            TpuOpCode::Atan,
            TpuOpCode::Erf,
        ] {
            let b = make_bundle(op, &[0], 5);
            assert!(vm.try_step_typed_unary_ext(&b, ElementType::F32, 0, &mut regs, &mut pool));
        }
        assert!(!vm.try_step_typed_unary_ext(
            &make_bundle(TpuOpCode::Sine, &[4], 5),
            ElementType::F32,
            4,
            &mut regs,
            &mut pool
        ));

        for op in [TpuOpCode::Erf, TpuOpCode::Sinh] {
            let b = make_bundle(op, &[1], 5);
            assert!(vm.try_step_typed_unary_ext(&b, ElementType::F64, 1, &mut regs, &mut pool));
        }
        assert!(!vm.try_step_typed_unary_ext(
            &make_bundle(TpuOpCode::Erf, &[4], 5),
            ElementType::F64,
            4,
            &mut regs,
            &mut pool
        ));
        assert!(!vm.try_step_typed_unary_ext(
            &make_bundle(TpuOpCode::Sine, &[1], 5),
            ElementType::F64,
            1,
            &mut regs,
            &mut pool
        ));

        for op in [
            TpuOpCode::Not,
            TpuOpCode::NegF32,
            TpuOpCode::PopulationCount,
            TpuOpCode::CountLeadingZeros,
        ] {
            let bu = make_bundle(op, &[2], 5);
            assert!(vm.try_step_typed_unary_ext(&bu, ElementType::U32, 2, &mut regs, &mut pool));
            let bs = make_bundle(op, &[3], 5);
            assert!(vm.try_step_typed_unary_ext(&bs, ElementType::S32, 3, &mut regs, &mut pool));
        }
        assert!(vm.try_step_typed_unary_ext(
            &make_bundle(TpuOpCode::Abs, &[3], 5),
            ElementType::S32,
            3,
            &mut regs,
            &mut pool
        ));
        assert!(!vm.try_step_typed_unary_ext(
            &make_bundle(TpuOpCode::Not, &[4], 5),
            ElementType::U32,
            4,
            &mut regs,
            &mut pool
        ));
        assert!(!vm.try_step_typed_unary_ext(
            &make_bundle(TpuOpCode::Not, &[4], 5),
            ElementType::S32,
            4,
            &mut regs,
            &mut pool
        ));

        for op in [
            TpuOpCode::NegF32,
            TpuOpCode::Abs,
            TpuOpCode::Floor,
            TpuOpCode::Ceil,
            TpuOpCode::Sqrt,
            TpuOpCode::Rsqrt,
            TpuOpCode::ExpF32,
            TpuOpCode::Expm1,
            TpuOpCode::Log,
            TpuOpCode::Log1p,
            TpuOpCode::TanhF32,
            TpuOpCode::Logistic,
        ] {
            let b = make_bundle(op, &[0], 5);
            assert!(vm.try_step_typed_bundle(&b, ElementType::F32, &mut regs, &mut pool));
        }
        assert!(!vm.try_step_typed_bundle(
            &make_bundle(TpuOpCode::ExpF32, &[4], 5),
            ElementType::F32,
            &mut regs,
            &mut pool
        ));
        assert!(!vm.try_step_typed_bundle(
            &make_bundle(TpuOpCode::ExpF32, &[99], 5),
            ElementType::F32,
            &mut regs,
            &mut pool
        ));
        assert!(!vm.try_step_typed_bundle(
            &make_bundle(TpuOpCode::Cholesky, &[0], 5),
            ElementType::F32,
            &mut regs,
            &mut pool
        ));
        let mut mis_un = make_bundle(TpuOpCode::ExpF32, &[0], 5);
        mis_un.attrs.input_shapes = vec![make_shape(ElementType::F64, &[2])];
        mis_un.attrs.output_shape = Some(make_shape(ElementType::F32, &[2]));
        assert!(!vm.try_step_typed_bundle(&mis_un, ElementType::F32, &mut regs, &mut pool));
    }

    /// Exercises `F32` and `U32` comparisons, arithmetic, bitwise, shift overflow, and splat broadcasting.
    #[test]
    fn test_typed_binary_cmp_f32_and_u32_ops() {
        let mut vm = TpuCoreVmState::new();
        let mut pool = ExecutionScratchPool::new();
        let mut regs = vec![
            TypedRegisterSlot::F32(vec![1.0, 4.0]),
            TypedRegisterSlot::F32(vec![2.0]),
            TypedRegisterSlot::F32(vec![1.0, 2.0, 3.0]),
            TypedRegisterSlot::U32(vec![10, 40]),
            TypedRegisterSlot::U32(vec![0, 35]),
            TypedRegisterSlot::U32(vec![3]),
            TypedRegisterSlot::U32(vec![1, 2, 3]),
            TypedRegisterSlot::Bytes(vec![1, 2, 3]),
            TypedRegisterSlot::default(),
        ];

        assert!(!vm.try_step_typed_binary_int_or_cmp(
            &make_bundle(TpuOpCode::CompareEq, &[0, 1], 8),
            ElementType::F32,
            ElementType::F32,
            &mut regs,
            &mut pool
        ));
        assert!(!vm.try_step_typed_binary_int_or_cmp(
            &make_bundle(TpuOpCode::AddF32, &[3, 5], 8),
            ElementType::U32,
            ElementType::F32,
            &mut regs,
            &mut pool
        ));

        for (op, dir) in [
            (TpuOpCode::CompareEq, "NE"),
            (TpuOpCode::CompareEq, "LE"),
            (TpuOpCode::CompareEq, "GE"),
            (TpuOpCode::CompareEq, "EQ"),
            (TpuOpCode::CompareLt, "LT"),
            (TpuOpCode::CompareGt, "GT"),
        ] {
            let mut bf = make_bundle(op, &[0, 1], 8);
            bf.attrs.comparison_direction = String::from(dir);
            assert!(vm.try_step_typed_binary_int_or_cmp(
                &bf,
                ElementType::F32,
                ElementType::Pred,
                &mut regs,
                &mut pool
            ));
            let mut bu = make_bundle(op, &[3, 5], 8);
            bu.attrs.comparison_direction = String::from(dir);
            assert!(vm.try_step_typed_binary_int_or_cmp(
                &bu,
                ElementType::U32,
                ElementType::Pred,
                &mut regs,
                &mut pool
            ));
        }
        assert!(vm.try_step_typed_binary_int_or_cmp(
            &make_bundle(TpuOpCode::CompareEq, &[1, 0], 8),
            ElementType::F32,
            ElementType::Pred,
            &mut regs,
            &mut pool
        ));
        assert!(!vm.try_step_typed_binary_int_or_cmp(
            &make_bundle(TpuOpCode::CompareEq, &[0, 2], 8),
            ElementType::F32,
            ElementType::Pred,
            &mut regs,
            &mut pool
        ));
        assert!(!vm.try_step_typed_binary_int_or_cmp(
            &make_bundle(TpuOpCode::CompareEq, &[7, 0], 8),
            ElementType::F32,
            ElementType::Pred,
            &mut regs,
            &mut pool
        ));
        assert!(!vm.try_step_typed_binary_int_or_cmp(
            &make_bundle(TpuOpCode::CompareEq, &[0, 7], 8),
            ElementType::F32,
            ElementType::Pred,
            &mut regs,
            &mut pool
        ));

        for op in [
            TpuOpCode::AddF32,
            TpuOpCode::AddS32,
            TpuOpCode::SubF32,
            TpuOpCode::MulF32,
            TpuOpCode::DivF32,
            TpuOpCode::Rem,
            TpuOpCode::MaxF32,
            TpuOpCode::MinF32,
            TpuOpCode::And,
            TpuOpCode::Or,
            TpuOpCode::XorBytes,
            TpuOpCode::ShiftLeft,
            TpuOpCode::ShiftRightLogical,
            TpuOpCode::ShiftRightArithmetic,
        ] {
            assert!(vm.try_step_typed_binary_int_or_cmp(
                &make_bundle(op, &[3, 4], 8),
                ElementType::U32,
                ElementType::U32,
                &mut regs,
                &mut pool
            ));
            assert!(vm.try_step_typed_binary_int_or_cmp(
                &make_bundle(op, &[3, 5], 8),
                ElementType::U32,
                ElementType::U32,
                &mut regs,
                &mut pool
            ));
        }
        assert!(vm.try_step_typed_binary_int_or_cmp(
            &make_bundle(TpuOpCode::AddF32, &[5, 3], 8),
            ElementType::U32,
            ElementType::U32,
            &mut regs,
            &mut pool
        ));
        assert!(!vm.try_step_typed_binary_int_or_cmp(
            &make_bundle(TpuOpCode::AddF32, &[3, 6], 8),
            ElementType::U32,
            ElementType::U32,
            &mut regs,
            &mut pool
        ));
        assert!(!vm.try_step_typed_binary_int_or_cmp(
            &make_bundle(TpuOpCode::AddF32, &[7, 3], 8),
            ElementType::U32,
            ElementType::U32,
            &mut regs,
            &mut pool
        ));
        assert!(!vm.try_step_typed_binary_int_or_cmp(
            &make_bundle(TpuOpCode::AddF32, &[3, 7], 8),
            ElementType::U32,
            ElementType::U32,
            &mut regs,
            &mut pool
        ));
        assert!(!vm.try_step_typed_binary_int_or_cmp(
            &make_bundle(TpuOpCode::Atan2, &[3, 4], 8),
            ElementType::U32,
            ElementType::U32,
            &mut regs,
            &mut pool
        ));
    }

    /// Exercises `S32` comparisons, arithmetic, div/rem-by-zero, XLA shift semantics, and splat broadcasting.
    #[test]
    fn test_typed_binary_s32_ops_shifts_and_splats() {
        let mut vm = TpuCoreVmState::new();
        let mut pool = ExecutionScratchPool::new();
        let mut regs = vec![
            TypedRegisterSlot::I32(vec![-16, 16, -8, 8]),
            TypedRegisterSlot::I32(vec![0, 2, 35, -1]),
            TypedRegisterSlot::I32(vec![35]),
            TypedRegisterSlot::I32(vec![1, 2, 3]),
            TypedRegisterSlot::Bytes(vec![1, 2, 3]),
            TypedRegisterSlot::default(),
        ];

        for (op, dir) in [
            (TpuOpCode::CompareEq, "NE"),
            (TpuOpCode::CompareEq, "LE"),
            (TpuOpCode::CompareEq, "GE"),
            (TpuOpCode::CompareEq, "EQ"),
            (TpuOpCode::CompareLt, "LT"),
            (TpuOpCode::CompareGt, "GT"),
        ] {
            let mut bs = make_bundle(op, &[0, 1], 5);
            bs.attrs.comparison_direction = String::from(dir);
            assert!(vm.try_step_typed_binary_int_or_cmp(
                &bs,
                ElementType::S32,
                ElementType::Pred,
                &mut regs,
                &mut pool
            ));
        }

        for op in [
            TpuOpCode::AddF32,
            TpuOpCode::AddS32,
            TpuOpCode::SubF32,
            TpuOpCode::MulF32,
            TpuOpCode::DivF32,
            TpuOpCode::Rem,
            TpuOpCode::MaxF32,
            TpuOpCode::MinF32,
            TpuOpCode::And,
            TpuOpCode::Or,
            TpuOpCode::XorBytes,
            TpuOpCode::ShiftLeft,
            TpuOpCode::ShiftRightLogical,
            TpuOpCode::ShiftRightArithmetic,
        ] {
            assert!(vm.try_step_typed_binary_int_or_cmp(
                &make_bundle(op, &[0, 1], 5),
                ElementType::S32,
                ElementType::S32,
                &mut regs,
                &mut pool
            ));
            assert!(vm.try_step_typed_binary_int_or_cmp(
                &make_bundle(op, &[0, 2], 5),
                ElementType::S32,
                ElementType::S32,
                &mut regs,
                &mut pool
            ));
        }
        assert!(vm.try_step_typed_binary_int_or_cmp(
            &make_bundle(TpuOpCode::ShiftRightArithmetic, &[2, 0], 5),
            ElementType::S32,
            ElementType::S32,
            &mut regs,
            &mut pool
        ));
        assert!(!vm.try_step_typed_binary_int_or_cmp(
            &make_bundle(TpuOpCode::AddF32, &[0, 3], 5),
            ElementType::S32,
            ElementType::S32,
            &mut regs,
            &mut pool
        ));
        assert!(!vm.try_step_typed_binary_int_or_cmp(
            &make_bundle(TpuOpCode::AddF32, &[4, 0], 5),
            ElementType::S32,
            ElementType::S32,
            &mut regs,
            &mut pool
        ));
        assert!(!vm.try_step_typed_binary_int_or_cmp(
            &make_bundle(TpuOpCode::AddF32, &[0, 4], 5),
            ElementType::S32,
            ElementType::S32,
            &mut regs,
            &mut pool
        ));
        assert!(!vm.try_step_typed_binary_int_or_cmp(
            &make_bundle(TpuOpCode::Atan2, &[0, 1], 5),
            ElementType::S32,
            ElementType::S32,
            &mut regs,
            &mut pool
        ));
        assert!(!vm.try_step_typed_binary_int_or_cmp(
            &make_bundle(TpuOpCode::AddF32, &[0, 1], 5),
            ElementType::F64,
            ElementType::F64,
            &mut regs,
            &mut pool
        ));
    }

    /// Exercises `try_step_fused_elementwise_typed`, `try_step_linalg_special_typed`, and `try_step_typed_ternary`.
    #[test]
    fn test_typed_fused_elementwise_linalg_special_and_ternary() {
        let mut vm = TpuCoreVmState::new();
        let mut pool = ExecutionScratchPool::new();
        let mut regs = vec![
            TypedRegisterSlot::Bytes(vec![0, 1]),
            TypedRegisterSlot::F32(vec![1.0, 2.0]),
            TypedRegisterSlot::F32(vec![10.0, 20.0]),
            TypedRegisterSlot::F32(vec![5.0]),
            TypedRegisterSlot::F32(vec![1.0, 2.0, 3.0]),
            TypedRegisterSlot::F32(Vec::new()),
            TypedRegisterSlot::Bytes(Vec::new()),
            TypedRegisterSlot::Bytes(vec![1, 2, 3]),
            TypedRegisterSlot::F32(vec![1.0, 2.0, 3.0, 4.0]),
            TypedRegisterSlot::default(),
        ];

        assert!(!vm.try_step_fused_elementwise_typed(
            &make_bundle(TpuOpCode::FusedElementwise, &[1], 9),
            &mut regs,
            &mut pool
        ));
        let dag = FusedElementwiseDag {
            kind: FusionKind::LoopElementwise,
            region_id: FusionRegionId(1),
            output_elems: 2,
            num_local_regs: 1,
            output_reg: 0,
            external_strides: vec![
                FusedExternalInputStride::contiguous(2),
                FusedExternalInputStride::contiguous(2),
                FusedExternalInputStride::contiguous(2),
            ],
            ops: vec![FusedMicroInstruction {
                opcode: TpuOpCode::Select,
                dst_reg: 0,
                src0: FusedOperandSource::ExternalInput(0),
                src1: FusedOperandSource::ExternalInput(1),
                src2: FusedOperandSource::ExternalInput(2),
                cmp_dir: 0,
            }],
        };
        let mut fb = make_bundle(TpuOpCode::FusedElementwise, &[0, 1, 2], 9);
        fb.attrs.fused_dag = Some(dag);
        fb.attrs.input_shapes = vec![
            make_shape(ElementType::Pred, &[2]),
            make_shape(ElementType::F32, &[2]),
            make_shape(ElementType::F32, &[2]),
        ];
        assert!(vm.try_step_fused_elementwise_typed(&fb, &mut regs, &mut pool));
        let mut fb_oob = fb.clone();
        fb_oob.operand_slots = vec![0, 99, 2];
        assert!(!vm.try_step_fused_elementwise_typed(&fb_oob, &mut regs, &mut pool));
        let mut fb_bad = fb;
        fb_bad.operand_slots = vec![0, 7, 2];
        assert!(!vm.try_step_fused_elementwise_typed(&fb_bad, &mut regs, &mut pool));

        assert!(!vm.try_step_linalg_special_typed(
            &make_bundle(TpuOpCode::DiagonalExtract, &[8], 9),
            ElementType::S32,
            ElementType::F32,
            &mut regs,
            &mut pool
        ));
        assert!(!vm.try_step_linalg_special_typed(
            &make_bundle(TpuOpCode::DiagonalExtract, &[8], 9),
            ElementType::F32,
            ElementType::S32,
            &mut regs,
            &mut pool
        ));
        assert!(!vm.try_step_linalg_special_typed(
            &make_bundle(TpuOpCode::DiagonalExtract, &[], 9),
            ElementType::F32,
            ElementType::F32,
            &mut regs,
            &mut pool
        ));
        assert!(!vm.try_step_linalg_special_typed(
            &make_bundle(TpuOpCode::DiagonalExtract, &[99], 9),
            ElementType::F32,
            ElementType::F32,
            &mut regs,
            &mut pool
        ));
        assert!(!vm.try_step_linalg_special_typed(
            &make_bundle(TpuOpCode::DiagonalExtract, &[7], 9),
            ElementType::F32,
            ElementType::F32,
            &mut regs,
            &mut pool
        ));
        assert!(!vm.try_step_linalg_special_typed(
            &make_bundle(TpuOpCode::DiagonalExtract, &[8], 9),
            ElementType::F32,
            ElementType::F32,
            &mut regs,
            &mut pool
        ));
        let mut d1d = make_bundle(TpuOpCode::DiagonalExtract, &[8], 9);
        d1d.attrs.input_shapes = vec![make_shape(ElementType::F32, &[4])];
        assert!(!vm.try_step_linalg_special_typed(
            &d1d,
            ElementType::F32,
            ElementType::F32,
            &mut regs,
            &mut pool
        ));
        for (op, dims) in [
            (TpuOpCode::DiagonalExtract, &[2_i64, 2][..]),
            (TpuOpCode::DiagonalExtract, &[0, 2][..]),
            (TpuOpCode::TraceSum, &[2, 2][..]),
        ] {
            let mut db = make_bundle(op, &[8], 9);
            db.attrs.input_shapes = vec![make_shape(ElementType::F32, dims)];
            assert!(vm.try_step_linalg_special_typed(
                &db,
                ElementType::F32,
                ElementType::F32,
                &mut regs,
                &mut pool
            ));
        }
        assert!(vm.try_step_linalg_special_typed(
            &make_bundle(TpuOpCode::OuterProductF32, &[1, 4], 9),
            ElementType::F32,
            ElementType::F32,
            &mut regs,
            &mut pool
        ));
        assert!(!vm.try_step_linalg_special_typed(
            &make_bundle(TpuOpCode::OuterProductF32, &[1], 9),
            ElementType::F32,
            ElementType::F32,
            &mut regs,
            &mut pool
        ));
        for ops in [[99, 1], [1, 99], [7, 1], [1, 7]] {
            assert!(!vm.try_step_linalg_special_typed(
                &make_bundle(TpuOpCode::OuterProductF32, &ops, 9),
                ElementType::F32,
                ElementType::F32,
                &mut regs,
                &mut pool
            ));
        }
        assert!(!vm.try_step_linalg_special_typed(
            &make_bundle(TpuOpCode::AddF32, &[1, 2], 9),
            ElementType::F32,
            ElementType::F32,
            &mut regs,
            &mut pool
        ));
    }

    /// Exercises `try_step_typed_ternary` (`Select` and `Clamp`) across all broadcast and guard arms.
    #[test]
    fn test_typed_ternary_select_and_clamp_all_branches() {
        let mut vm = TpuCoreVmState::new();
        let mut pool = ExecutionScratchPool::new();
        let mut regs = vec![
            TypedRegisterSlot::Bytes(vec![0, 1]),
            TypedRegisterSlot::Bytes(vec![1]),
            TypedRegisterSlot::F32(vec![1.0, 2.0]),
            TypedRegisterSlot::F32(vec![5.0]),
            TypedRegisterSlot::F32(vec![1.0, 2.0, 3.0]),
            TypedRegisterSlot::F32(Vec::new()),
            TypedRegisterSlot::Bytes(Vec::new()),
            TypedRegisterSlot::Bytes(vec![1, 2, 3]),
            TypedRegisterSlot::default(),
        ];

        assert!(!vm.try_step_typed_ternary(
            &make_bundle(TpuOpCode::Select, &[0, 2], 8),
            ElementType::F32,
            &mut regs,
            &mut pool
        ));
        assert!(!vm.try_step_typed_ternary(
            &make_bundle(TpuOpCode::Select, &[0, 2, 2], 8),
            ElementType::S64,
            &mut regs,
            &mut pool
        ));
        assert!(!vm.try_step_typed_ternary(
            &make_bundle(TpuOpCode::Select, &[0, 2, 99], 8),
            ElementType::F32,
            &mut regs,
            &mut pool
        ));

        for (ops, ok) in [
            ([0, 2, 2], true),
            ([1, 2, 2], true),
            ([0, 3, 2], true),
            ([0, 2, 3], true),
            ([0, 7, 2], false),
            ([0, 2, 7], false),
            ([6, 5, 5], false),
            ([0, 4, 4], false),
            ([7, 2, 4], false),
            ([7, 4, 2], false),
        ] {
            assert_eq!(
                vm.try_step_typed_ternary(
                    &make_bundle(TpuOpCode::Select, &ops, 8),
                    ElementType::F32,
                    &mut regs,
                    &mut pool
                ),
                ok
            );
        }

        for (ops, ok) in [
            ([2, 2, 2], true),
            ([3, 2, 2], true),
            ([2, 3, 2], true),
            ([2, 2, 3], true),
            ([7, 2, 2], false),
            ([2, 7, 2], false),
            ([2, 2, 7], false),
            ([5, 5, 5], false),
            ([2, 4, 4], false),
            ([4, 2, 4], false),
            ([4, 4, 2], false),
        ] {
            assert_eq!(
                vm.try_step_typed_ternary(
                    &make_bundle(TpuOpCode::Clamp, &ops, 8),
                    ElementType::F32,
                    &mut regs,
                    &mut pool
                ),
                ok
            );
        }
        assert!(!vm.try_step_typed_ternary(
            &make_bundle(TpuOpCode::AddF32, &[2, 2, 2], 8),
            ElementType::F32,
            &mut regs,
            &mut pool
        ));
    }

    /// Exercises `try_step_dot_general_typed` across 2D, 3D batched, transpose modes, epilogue DAGs, and guards.
    #[test]
    fn test_typed_dot_general_2d_3d_transposes_epilogue_and_guards() {
        let mut vm = TpuCoreVmState::new();
        let mut pool = ExecutionScratchPool::new();
        let mut regs = vec![
            TypedRegisterSlot::F32(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]),
            TypedRegisterSlot::F32(vec![1.0, 0.5, 2.0, 1.5, 3.0, 2.5]),
            TypedRegisterSlot::F32(vec![1.0; 12]),
            TypedRegisterSlot::Bytes(vec![1, 0, 1, 0]),
            TypedRegisterSlot::F32(vec![0.25; 4]),
            TypedRegisterSlot::Bytes(vec![1, 2, 3]),
            TypedRegisterSlot::default(),
        ];

        let base = make_bundle(TpuOpCode::DotGeneralF32, &[0, 1], 6);
        assert!(!vm.try_step_dot_general_typed(
            &base,
            ElementType::S32,
            ElementType::F32,
            &mut regs,
            &mut pool
        ));
        assert!(!vm.try_step_dot_general_typed(
            &base,
            ElementType::F32,
            ElementType::S32,
            &mut regs,
            &mut pool
        ));
        assert!(!vm.try_step_dot_general_typed(
            &make_bundle(TpuOpCode::DotGeneralF32, &[0], 6),
            ElementType::F32,
            ElementType::F32,
            &mut regs,
            &mut pool
        ));
        assert!(!vm.try_step_dot_general_typed(
            &base,
            ElementType::F32,
            ElementType::F32,
            &mut regs,
            &mut pool
        ));

        let mut d2 = base;
        d2.attrs.precision_mode = PrecisionMode::HighestF32;
        d2.attrs.input_shapes = vec![
            make_shape(ElementType::F32, &[2, 3]),
            make_shape(ElementType::F32, &[3, 2]),
        ];
        d2.attrs.dot_lhs_contracting_dims = vec![1];
        d2.attrs.dot_rhs_contracting_dims = vec![0];
        assert!(vm.try_step_dot_general_typed(
            &d2,
            ElementType::F32,
            ElementType::F32,
            &mut regs,
            &mut pool
        ));

        for (ldims, rdims, lc, rc, ok) in [
            ([3_i64, 2], [3_i64, 2], 0_usize, 0_usize, true),
            ([2, 3], [2, 3], 1, 1, true),
            ([3, 2], [2, 3], 0, 1, true),
            ([2, 3], [3, 2], 2, 0, false),
            ([2, 3], [3, 2], 1, 2, false),
            ([2, 3], [2, 2], 1, 0, false),
        ] {
            let mut b = d2.clone();
            b.attrs.input_shapes = vec![
                make_shape(ElementType::F32, &ldims),
                make_shape(ElementType::F32, &rdims),
            ];
            b.attrs.dot_lhs_contracting_dims = vec![lc];
            b.attrs.dot_rhs_contracting_dims = vec![rc];
            assert_eq!(
                vm.try_step_dot_general_typed(
                    &b,
                    ElementType::F32,
                    ElementType::F32,
                    &mut regs,
                    &mut pool
                ),
                ok
            );
        }

        for (lb, rb, lsh, rsh, lc, rc, ok) in [
            (
                &[0_usize][..],
                &[0_usize][..],
                &[2_i64, 2, 3][..],
                &[2_i64, 3, 2][..],
                &[2_usize][..],
                &[1_usize][..],
                true,
            ),
            (
                &[0][..],
                &[0][..],
                &[2, 3, 2][..],
                &[2, 3, 2][..],
                &[1][..],
                &[1][..],
                true,
            ),
            (
                &[0][..],
                &[0][..],
                &[2, 2, 3][..],
                &[2, 2, 3][..],
                &[2][..],
                &[2][..],
                true,
            ),
            (
                &[0][..],
                &[0][..],
                &[2, 3, 2][..],
                &[2, 2, 3][..],
                &[1][..],
                &[2][..],
                true,
            ),
            (
                &[1][..],
                &[0][..],
                &[2, 2, 3][..],
                &[2, 3, 2][..],
                &[2][..],
                &[1][..],
                false,
            ),
            (
                &[0][..],
                &[1][..],
                &[2, 2, 3][..],
                &[2, 3, 2][..],
                &[2][..],
                &[1][..],
                false,
            ),
            (
                &[0][..],
                &[0][..],
                &[2, 3][..],
                &[2, 3, 2][..],
                &[2][..],
                &[1][..],
                false,
            ),
            (
                &[0][..],
                &[0][..],
                &[2, 2, 3][..],
                &[3, 2][..],
                &[2][..],
                &[1][..],
                false,
            ),
            (
                &[0][..],
                &[0][..],
                &[2, 2, 3][..],
                &[1, 3, 2][..],
                &[2][..],
                &[1][..],
                false,
            ),
            (
                &[0][..],
                &[0][..],
                &[2, 2, 3][..],
                &[2, 3, 2][..],
                &[][..],
                &[1][..],
                false,
            ),
            (
                &[0][..],
                &[0][..],
                &[2, 2, 3][..],
                &[2, 3, 2][..],
                &[2][..],
                &[][..],
                false,
            ),
            (
                &[0][..],
                &[0][..],
                &[2, 2, 3][..],
                &[2, 3, 2][..],
                &[0][..],
                &[1][..],
                false,
            ),
            (
                &[0][..],
                &[0][..],
                &[2, 2, 3][..],
                &[2, 3, 2][..],
                &[2][..],
                &[0][..],
                false,
            ),
            (
                &[0][..],
                &[0][..],
                &[2, 2, 3][..],
                &[2, 2, 2][..],
                &[2][..],
                &[1][..],
                false,
            ),
            (
                &[][..],
                &[0][..],
                &[2, 3][..],
                &[3, 2][..],
                &[1][..],
                &[0][..],
                false,
            ),
            (
                &[][..],
                &[][..],
                &[2, 3][..],
                &[1, 3, 2][..],
                &[1][..],
                &[0][..],
                false,
            ),
            (
                &[][..],
                &[][..],
                &[2, 3][..],
                &[3, 2][..],
                &[][..],
                &[0][..],
                false,
            ),
            (
                &[][..],
                &[][..],
                &[2, 3][..],
                &[3, 2][..],
                &[1][..],
                &[][..],
                false,
            ),
        ] {
            let mut b = make_bundle(TpuOpCode::DotGeneralF32, &[2, 2], 6);
            b.attrs.dot_lhs_batch_dims = lb.to_vec();
            b.attrs.dot_rhs_batch_dims = rb.to_vec();
            b.attrs.input_shapes = vec![
                make_shape(ElementType::F32, lsh),
                make_shape(ElementType::F32, rsh),
            ];
            b.attrs.dot_lhs_contracting_dims = lc.to_vec();
            b.attrs.dot_rhs_contracting_dims = rc.to_vec();
            assert_eq!(
                vm.try_step_dot_general_typed(
                    &b,
                    ElementType::F32,
                    ElementType::F32,
                    &mut regs,
                    &mut pool
                ),
                ok
            );
        }

        let mut d_ep = d2;
        d_ep.operand_slots = vec![0, 1, 3, 4];
        assert!(!vm.try_step_dot_general_typed(
            &d_ep,
            ElementType::F32,
            ElementType::F32,
            &mut regs,
            &mut pool
        ));
        d_ep.attrs
            .input_shapes
            .push(make_shape(ElementType::Pred, &[4]));
        d_ep.attrs
            .input_shapes
            .push(make_shape(ElementType::F32, &[4]));
        d_ep.attrs.fused_dag = Some(FusedElementwiseDag {
            kind: FusionKind::OutputDotEpilogue,
            region_id: FusionRegionId(2),
            output_elems: 4,
            num_local_regs: 1,
            output_reg: 0,
            external_strides: vec![
                FusedExternalInputStride::contiguous(4),
                FusedExternalInputStride::contiguous(4),
                FusedExternalInputStride::contiguous(4),
            ],
            ops: vec![FusedMicroInstruction {
                opcode: TpuOpCode::Select,
                dst_reg: 0,
                src0: FusedOperandSource::ExternalInput(1),
                src1: FusedOperandSource::ExternalInput(0),
                src2: FusedOperandSource::ExternalInput(2),
                cmp_dir: 0,
            }],
        });
        assert!(vm.try_step_dot_general_typed(
            &d_ep,
            ElementType::F32,
            ElementType::F32,
            &mut regs,
            &mut pool
        ));
    }

    /// Exercises remaining `try_step_dot_general_typed` shape/element/promotion guards.
    #[test]
    fn test_typed_dot_general_remaining_guards() {
        let mut vm = TpuCoreVmState::new();
        let mut pool = ExecutionScratchPool::new();
        let mut regs = vec![
            TypedRegisterSlot::F32(vec![1.0; 4]),
            TypedRegisterSlot::F32(vec![1.0; 6]),
            TypedRegisterSlot::Bytes(vec![1, 2, 3]),
            TypedRegisterSlot::default(),
        ];

        let mut d = make_bundle(TpuOpCode::DotGeneralF32, &[0, 0], 3);
        d.attrs.dot_lhs_contracting_dims = vec![1];
        d.attrs.dot_rhs_contracting_dims = vec![0];
        d.attrs.input_shapes = vec![
            make_shape(ElementType::S32, &[2, 2]),
            make_shape(ElementType::F32, &[2, 2]),
        ];
        assert!(!vm.try_step_dot_general_typed(
            &d,
            ElementType::F32,
            ElementType::F32,
            &mut regs,
            &mut pool
        ));
        d.attrs.input_shapes = vec![
            make_shape(ElementType::F32, &[2, 2]),
            make_shape(ElementType::S32, &[2, 2]),
        ];
        assert!(!vm.try_step_dot_general_typed(
            &d,
            ElementType::F32,
            ElementType::F32,
            &mut regs,
            &mut pool
        ));

        d.attrs.input_shapes = vec![
            make_shape(ElementType::F32, &[2, 2]),
            make_shape(ElementType::F32, &[2, 2]),
        ];
        let mut d_oob = d.clone();
        d_oob.operand_slots = vec![0, 99];
        assert!(!vm.try_step_dot_general_typed(
            &d_oob,
            ElementType::F32,
            ElementType::F32,
            &mut regs,
            &mut pool
        ));
        let mut d_np = d.clone();
        d_np.operand_slots = vec![2, 0];
        assert!(!vm.try_step_dot_general_typed(
            &d_np,
            ElementType::F32,
            ElementType::F32,
            &mut regs,
            &mut pool
        ));
        let mut dot_bad_lhs_count = d.clone();
        dot_bad_lhs_count.operand_slots = vec![1, 0];
        assert!(!vm.try_step_dot_general_typed(
            &dot_bad_lhs_count,
            ElementType::F32,
            ElementType::F32,
            &mut regs,
            &mut pool
        ));
        let mut dot_high_prec = d.clone();
        dot_high_prec.attrs.precision_mode = PrecisionMode::HighBf16ThreePass;
        assert!(!vm.try_step_dot_general_typed(
            &dot_high_prec,
            ElementType::F32,
            ElementType::F32,
            &mut regs,
            &mut pool
        ));
        let mut dot_bad_rhs_size = d;
        dot_bad_rhs_size.operand_slots = vec![0, 1];
        assert!(!vm.try_step_dot_general_typed(
            &dot_bad_rhs_size,
            ElementType::F32,
            ElementType::F32,
            &mut regs,
            &mut pool
        ));

        let mut dot_bf16 = make_bundle(TpuOpCode::DotGeneralF32, &[0, 0], 3);
        dot_bf16.attrs.dot_lhs_contracting_dims = vec![1];
        dot_bf16.attrs.dot_rhs_contracting_dims = vec![0];
        dot_bf16.attrs.input_shapes = vec![
            make_shape(ElementType::Bf16, &[2, 2]),
            make_shape(ElementType::Bf16, &[2, 2]),
        ];
        let mut bf16_regs = vec![
            TypedRegisterSlot::Bytes(vec![0x80_u8, 0x3F, 0x80, 0x3F, 0x80, 0x3F, 0x80, 0x3F]),
            TypedRegisterSlot::default(),
            TypedRegisterSlot::default(),
            TypedRegisterSlot::default(),
        ];
        assert!(vm.try_step_dot_general_typed(
            &dot_bf16,
            ElementType::Bf16,
            ElementType::F32,
            &mut bf16_regs,
            &mut pool
        ));
    }

    /// Exercises `try_step_typed_bundle` strided reductions and `F32`, `Bf16`, `F64`, and `S64` binary ops.
    #[test]
    fn test_typed_bundle_reductions_f32_bf16_f64_s64_and_fallbacks() {
        let mut vm = TpuCoreVmState::new();
        let mut pool = ExecutionScratchPool::new();
        let bf16_two = [0x00_u8, 0x40, 0xC0, 0x7F];
        let mut regs = vec![
            TypedRegisterSlot::F32(vec![1.0, 2.0, 3.0, 4.0]),
            TypedRegisterSlot::F32(vec![2.0]),
            TypedRegisterSlot::F32(vec![1.0, 2.0, 3.0]),
            TypedRegisterSlot::Bytes(bf16_two.to_vec()),
            TypedRegisterSlot::Bytes(vec![1, 2, 3]),
            TypedRegisterSlot::Bytes(Vec::new()),
            TypedRegisterSlot::F64(vec![2.0, 5.0]),
            TypedRegisterSlot::F64(vec![1.0]),
            TypedRegisterSlot::I64(vec![10, -4]),
            TypedRegisterSlot::I64(vec![3]),
            TypedRegisterSlot::default(),
        ];

        let mut b_extra = make_bundle(TpuOpCode::TopK, &[0], 10);
        b_extra.attrs.extra_output_shapes = vec![make_shape(ElementType::S32, &[2])];
        assert!(!vm.try_step_typed_bundle(&b_extra, ElementType::F32, &mut regs, &mut pool));

        for (op, rkind) in [
            (TpuOpCode::ReduceMax, CollectiveReductionOp::Max),
            (TpuOpCode::ReduceMin, CollectiveReductionOp::Min),
            (TpuOpCode::ReduceSumF32, CollectiveReductionOp::Product),
            (TpuOpCode::ReduceSumF32, CollectiveReductionOp::Sum),
        ] {
            let mut rb = make_bundle(op, &[0], 10);
            rb.attrs.input_shapes = vec![make_shape(ElementType::F32, &[2, 2])];
            rb.attrs.output_shape = Some(make_shape(ElementType::F32, &[2]));
            rb.attrs.reduce_dims = vec![1];
            rb.attrs.reduce_op_kind = rkind;
            assert!(vm.try_step_typed_bundle(&rb, ElementType::F32, &mut regs, &mut pool));
        }
        let mut rb_s32 = make_bundle(TpuOpCode::ReduceSumF32, &[0], 10);
        rb_s32.attrs.reduce_dims = vec![0];
        assert!(!vm.try_step_typed_bundle(&rb_s32, ElementType::S32, &mut regs, &mut pool));
        let mut rb_out_s32 = rb_s32.clone();
        rb_out_s32.attrs.input_shapes = vec![make_shape(ElementType::F32, &[4])];
        rb_out_s32.attrs.output_shape = Some(make_shape(ElementType::S32, &[1]));
        assert!(!vm.try_step_typed_bundle(&rb_out_s32, ElementType::F32, &mut regs, &mut pool));
        let mut rb_no_op = make_bundle(TpuOpCode::ReduceSumF32, &[], 10);
        rb_no_op.attrs.reduce_dims = vec![0];
        assert!(!vm.try_step_typed_bundle(&rb_no_op, ElementType::F32, &mut regs, &mut pool));
        let mut rb_oob = make_bundle(TpuOpCode::ReduceSumF32, &[99], 10);
        rb_oob.attrs.reduce_dims = vec![0];
        assert!(!vm.try_step_typed_bundle(&rb_oob, ElementType::F32, &mut regs, &mut pool));
        let mut rb_np = make_bundle(TpuOpCode::ReduceSumF32, &[4], 10);
        rb_np.attrs.reduce_dims = vec![0];
        assert!(!vm.try_step_typed_bundle(&rb_np, ElementType::F32, &mut regs, &mut pool));
        let mut b_sub = make_bundle(TpuOpCode::Identity, &[0], 10);
        b_sub.attrs.sub_computations = vec![Vec::new()];
        assert!(!vm.try_step_typed_bundle(&b_sub, ElementType::F32, &mut regs, &mut pool));

        for op in [
            TpuOpCode::AddF32,
            TpuOpCode::SubF32,
            TpuOpCode::MulF32,
            TpuOpCode::DivF32,
            TpuOpCode::MaxF32,
            TpuOpCode::MinF32,
        ] {
            assert!(vm.try_step_typed_bundle(
                &make_bundle(op, &[0, 0], 10),
                ElementType::F32,
                &mut regs,
                &mut pool
            ));
            assert!(vm.try_step_typed_bundle(
                &make_bundle(op, &[0, 1], 10),
                ElementType::F32,
                &mut regs,
                &mut pool
            ));
        }
        assert!(vm.try_step_typed_bundle(
            &make_bundle(TpuOpCode::AddS32, &[1, 0], 10),
            ElementType::F32,
            &mut regs,
            &mut pool
        ));
        assert!(!vm.try_step_typed_bundle(
            &make_bundle(TpuOpCode::AddF32, &[0, 2], 10),
            ElementType::F32,
            &mut regs,
            &mut pool
        ));
        assert!(!vm.try_step_typed_bundle(
            &make_bundle(TpuOpCode::AddF32, &[4, 0], 10),
            ElementType::F32,
            &mut regs,
            &mut pool
        ));
        assert!(!vm.try_step_typed_bundle(
            &make_bundle(TpuOpCode::AddF32, &[0, 4], 10),
            ElementType::F32,
            &mut regs,
            &mut pool
        ));
        assert!(!vm.try_step_typed_bundle(
            &make_bundle(TpuOpCode::AddF32, &[99, 0], 10),
            ElementType::F32,
            &mut regs,
            &mut pool
        ));
        assert!(!vm.try_step_typed_bundle(
            &make_bundle(TpuOpCode::AddF32, &[0, 99], 10),
            ElementType::F32,
            &mut regs,
            &mut pool
        ));
        let mut mis_bin = make_bundle(TpuOpCode::AddF32, &[0, 0], 10);
        mis_bin.attrs.input_shapes = vec![make_shape(ElementType::F32, &[4])];
        mis_bin.attrs.output_shape = Some(make_shape(ElementType::S32, &[4]));
        assert!(!vm.try_step_typed_bundle(&mis_bin, ElementType::F32, &mut regs, &mut pool));
        let mut mis_rhs_et = make_bundle(TpuOpCode::AddF32, &[0, 0], 10);
        mis_rhs_et.attrs.input_shapes = vec![
            make_shape(ElementType::F32, &[4]),
            make_shape(ElementType::S32, &[4]),
        ];
        assert!(!vm.try_step_typed_bundle(&mis_rhs_et, ElementType::F32, &mut regs, &mut pool));

        for op in [TpuOpCode::AddF32, TpuOpCode::SubF32, TpuOpCode::MulF32] {
            assert!(vm.try_step_typed_bundle(
                &make_bundle(op, &[3, 3], 10),
                ElementType::Bf16,
                &mut regs,
                &mut pool
            ));
            assert!(vm.try_step_typed_bundle(
                &make_bundle(op, &[6, 6], 10),
                ElementType::F64,
                &mut regs,
                &mut pool
            ));
        }
        assert!(!vm.try_step_typed_bundle(
            &make_bundle(TpuOpCode::AddF32, &[5, 3], 10),
            ElementType::Bf16,
            &mut regs,
            &mut pool
        ));
        assert!(!vm.try_step_typed_bundle(
            &make_bundle(TpuOpCode::AddF32, &[3, 4], 10),
            ElementType::Bf16,
            &mut regs,
            &mut pool
        ));
        assert!(!vm.try_step_typed_bundle(
            &make_bundle(TpuOpCode::AddF32, &[4, 4], 10),
            ElementType::Bf16,
            &mut regs,
            &mut pool
        ));
        assert!(!vm.try_step_typed_bundle(
            &make_bundle(TpuOpCode::AddF32, &[4, 6], 10),
            ElementType::F64,
            &mut regs,
            &mut pool
        ));
        assert!(!vm.try_step_typed_bundle(
            &make_bundle(TpuOpCode::AddF32, &[6, 4], 10),
            ElementType::F64,
            &mut regs,
            &mut pool
        ));
        assert!(!vm.try_step_typed_bundle(
            &make_bundle(TpuOpCode::AddF32, &[6, 7], 10),
            ElementType::F64,
            &mut regs,
            &mut pool
        ));

        for op in [
            TpuOpCode::AddF32,
            TpuOpCode::AddS32,
            TpuOpCode::SubF32,
            TpuOpCode::MulF32,
            TpuOpCode::And,
            TpuOpCode::Or,
            TpuOpCode::XorBytes,
        ] {
            assert!(vm.try_step_typed_bundle(
                &make_bundle(op, &[8, 8], 10),
                ElementType::S64,
                &mut regs,
                &mut pool
            ));
        }
        assert!(!vm.try_step_typed_bundle(
            &make_bundle(TpuOpCode::AddF32, &[4, 8], 10),
            ElementType::S64,
            &mut regs,
            &mut pool
        ));
        assert!(!vm.try_step_typed_bundle(
            &make_bundle(TpuOpCode::AddF32, &[8, 4], 10),
            ElementType::S64,
            &mut regs,
            &mut pool
        ));
        assert!(!vm.try_step_typed_bundle(
            &make_bundle(TpuOpCode::AddF32, &[8, 9], 10),
            ElementType::S64,
            &mut regs,
            &mut pool
        ));
        assert!(!vm.try_step_typed_bundle(
            &make_bundle(TpuOpCode::AddF32, &[3, 3], 10),
            ElementType::S8,
            &mut regs,
            &mut pool
        ));
    }

    /// Exercises `step_while_bundle_typed` and missing-operand PRNG dynamic bounds fallbacks.
    #[test]
    fn test_typed_while_loop_and_missing_prng_bounds() {
        let mut vm = TpuCoreVmState::new();
        let mut pool = ExecutionScratchPool::new();
        let mut last_res = Vec::new();

        let mut u_missing = make_bundle(TpuOpCode::Threefry2x32Fused, &[], 0);
        u_missing.attrs.prng_fusion = Some(RngDistributionFusionAttr::UniformF32 {
            key_mode: PrngKeyInputMode::PackedKey2xU32,
            half_lanes: 1,
            output_elems: 2,
            iota_counters: true,
            mantissa_shift: 9,
            const_minval_bits: None,
            const_maxval_bits: None,
        });
        let mut r_missing = make_bundle(TpuOpCode::Threefry2x32Fused, &[], 0);
        r_missing.attrs.prng_fusion = Some(RngDistributionFusionAttr::RandIntI32 {
            key_mode: PrngKeyInputMode::SplitKeyWords,
            half_lanes: 1,
            output_elems: 2,
            const_minval: None,
            const_maxval: None,
        });
        let mut one_reg = vec![TypedRegisterSlot::default()];
        assert!(vm.try_step_threefry_fused_typed(&u_missing, &mut one_reg, &mut pool));
        assert!(vm.try_step_threefry_fused_typed(&r_missing, &mut one_reg, &mut pool));

        let mut wb = make_bundle(TpuOpCode::While, &[0], 1);
        wb.attrs.while_state_slots = vec![1];
        wb.attrs.while_cond_slot = Some(2);
        wb.attrs.while_body_slots = vec![3];
        let mut cond_cmp = make_bundle(TpuOpCode::CompareLt, &[1, 4], 2);
        cond_cmp.attrs.input_shapes = vec![
            make_shape(ElementType::S32, &[1]),
            make_shape(ElementType::S32, &[1]),
        ];
        cond_cmp.attrs.output_shape = Some(make_shape(ElementType::Pred, &[1]));
        let mut body_inc = make_bundle(TpuOpCode::AddS32, &[1, 5], 3);
        body_inc.attrs.input_shapes = vec![
            make_shape(ElementType::S32, &[1]),
            make_shape(ElementType::S32, &[1]),
        ];
        body_inc.attrs.output_shape = Some(make_shape(ElementType::S32, &[1]));
        wb.attrs.sub_computations = vec![vec![cond_cmp], vec![body_inc]];
        let mut w_regs = vec![
            TypedRegisterSlot::I32(vec![0]),
            TypedRegisterSlot::default(),
            TypedRegisterSlot::default(),
            TypedRegisterSlot::default(),
            TypedRegisterSlot::I32(vec![2]),
            TypedRegisterSlot::I32(vec![1]),
        ];
        vm.step_while_bundle_typed(&wb, ElementType::S32, &mut w_regs, &mut pool, &mut last_res);
        assert_eq!(
            w_regs.get(1).map(TypedRegisterSlot::as_i32_slice),
            Some(&[2_i32][..])
        );

        let wb_empty = make_bundle(TpuOpCode::While, &[99], 0);
        vm.step_while_bundle_typed(
            &wb_empty,
            ElementType::S32,
            &mut one_reg,
            &mut pool,
            &mut last_res,
        );
        let mut wb_oob = make_bundle(TpuOpCode::While, &[99], 0);
        wb_oob.attrs.while_state_slots = vec![99];
        wb_oob.attrs.while_cond_slot = Some(0);
        wb_oob.attrs.while_body_slots = vec![99];
        one_reg = vec![TypedRegisterSlot::Bytes(vec![1])];
        let clr_cond = TpuInstructionBundle {
            attrs: InstructionAttrs {
                constant_bytes: vec![0],
                ..InstructionAttrs::default()
            },
            ..make_bundle(TpuOpCode::Constant, &[], 0)
        };
        wb_oob.attrs.sub_computations = vec![Vec::new(), vec![clr_cond]];
        vm.step_while_bundle_typed(
            &wb_oob,
            ElementType::S32,
            &mut one_reg,
            &mut pool,
            &mut last_res,
        );
    }

    /// Exercises `step_conditional_bundle_typed` across indexed and predicate modes.
    #[test]
    fn test_typed_conditional_indexed_and_predicate() {
        let mut vm = TpuCoreVmState::new();
        let mut pool = ExecutionScratchPool::new();
        let mut last_res = Vec::new();
        let br_first = TpuInstructionBundle {
            attrs: InstructionAttrs {
                constant_bytes: vec![10, 0, 0, 0],
                ..InstructionAttrs::default()
            },
            ..make_bundle(TpuOpCode::Constant, &[], 2)
        };
        let br_second = TpuInstructionBundle {
            attrs: InstructionAttrs {
                constant_bytes: vec![20, 0, 0, 0],
                ..InstructionAttrs::default()
            },
            ..make_bundle(TpuOpCode::Constant, &[], 3)
        };
        for (indexed, sel_slot, with_shape, with_br_outs) in [
            (true, Some(0_usize), true, true),
            (true, Some(1), false, true),
            (true, None, false, false),
            (false, Some(0), false, true),
            (false, Some(1), false, true),
            (false, None, false, true),
        ] {
            let mut cb = make_bundle(TpuOpCode::Conditional, sel_slot.as_slice(), 4);
            cb.attrs.conditional_is_indexed = indexed;
            if with_shape {
                cb.attrs.input_shapes = vec![make_shape(ElementType::S32, &[1])];
            }
            cb.attrs.sub_computations = vec![vec![br_first.clone()], vec![br_second.clone()]];
            if with_br_outs {
                cb.attrs.branch_output_slots = vec![vec![2, 99], vec![3]];
            }
            cb.attrs.conditional_result_slots = vec![4, 5];
            let mut c_regs = vec![
                TypedRegisterSlot::I32(vec![-1]),
                TypedRegisterSlot::I32(vec![0]),
                TypedRegisterSlot::default(),
                TypedRegisterSlot::default(),
                TypedRegisterSlot::default(),
                TypedRegisterSlot::default(),
            ];
            vm.step_typed_bundle_list(
                std::slice::from_ref(&cb),
                ElementType::S32,
                &mut c_regs,
                &mut pool,
                &mut last_res,
            );
        }
    }

    /// Exercises `compute_top_level_slot_last_uses`, degenerate control-flow fallbacks, and `execute_compiled_program_typed_slots`.
    #[test]
    fn test_liveness_bounds_fallbacks_and_duplicate_program_outputs() {
        let mut vm = TpuCoreVmState::new();
        let mut pool = ExecutionScratchPool::new();
        let mut last_res = Vec::new();

        let mut nested_child = make_bundle(TpuOpCode::Conditional, &[0], 1);
        nested_child.attrs.conditional_result_slots = vec![1];
        nested_child.attrs.branch_output_slots = vec![vec![0]];
        nested_child.attrs.sub_computations = vec![vec![make_bundle(TpuOpCode::Identity, &[0], 1)]];
        let mut parent_cf = make_bundle(TpuOpCode::While, &[0], 2);
        parent_cf.attrs.while_state_slots = vec![1];
        parent_cf.attrs.while_cond_slot = Some(2);
        parent_cf.attrs.while_body_slots = vec![1];
        parent_cf.attrs.branch_output_slots = vec![vec![1]];
        parent_cf.attrs.sub_computations = vec![vec![nested_child], Vec::new()];
        let dup_def1 = make_bundle(TpuOpCode::Identity, &[1], 3);
        let dup_def2 = make_bundle(TpuOpCode::Identity, &[1], 3);
        let bundles_for_lu = vec![parent_cf, dup_def1, dup_def2];
        let lu_full = TpuCoreVmState::compute_top_level_slot_last_uses(&bundles_for_lu, &[3], 5);
        assert_eq!(lu_full.get(1).copied(), Some(usize::MAX));
        assert_eq!(lu_full.get(3).copied(), Some(usize::MAX));
        let lu_empty = TpuCoreVmState::compute_top_level_slot_last_uses(&bundles_for_lu, &[3], 0);
        assert_eq!(lu_empty, Vec::<usize>::new());

        let while_no_state = make_bundle(TpuOpCode::While, &[0], 0);
        let mut while_single_sub = make_bundle(TpuOpCode::While, &[0], 0);
        while_single_sub.attrs.while_state_slots = vec![0];
        while_single_sub.attrs.sub_computations = vec![Vec::new()];
        let cond_no_results = make_bundle(TpuOpCode::Conditional, &[0], 0);
        let mut cond_no_subs = make_bundle(TpuOpCode::Conditional, &[0], 0);
        cond_no_subs.attrs.conditional_result_slots = vec![0];
        let mut multi_b = make_bundle(TpuOpCode::TopK, &[0], 0);
        multi_b.attrs.extra_output_shapes = vec![make_shape(ElementType::S32, &[1])];
        let oob_fb = make_bundle(TpuOpCode::Cholesky, &[99, 2], 99);
        let mut tiny_regs = vec![
            TypedRegisterSlot::F32(vec![4.0]),
            TypedRegisterSlot::default(),
        ];
        vm.step_typed_bundle_list_with_liveness(
            &[
                while_no_state,
                while_single_sub,
                cond_no_results,
                cond_no_subs,
                multi_b,
                oob_fb,
            ],
            ElementType::F32,
            &mut tiny_regs,
            &mut pool,
            &mut last_res,
            Some((0, &[5, 5, 5])),
        );

        let b_neg = make_bundle(TpuOpCode::NegF32, &[0], 1);
        let prog_dup = make_program(
            vec![b_neg],
            vec![1, 1],
            vec![make_shape(ElementType::F32, &[1])],
        );
        let outs_dup = vm.execute_compiled_program_typed_slots(
            &prog_dup,
            vec![TypedRegisterSlot::F32(vec![3.0])],
            3,
        );
        assert_eq!(outs_dup.len(), 3);

        let prog_empty_fb = make_program(Vec::new(), Vec::new(), Vec::new());
        let outs_empty = vm.execute_compiled_program_typed_slots(
            &prog_empty_fb,
            vec![TypedRegisterSlot::U32(vec![77])],
            1,
        );
        assert_eq!(outs_empty.len(), 1);

        let mut wb_fb = make_bundle(TpuOpCode::While, &[0], 0);
        wb_fb.attrs.while_state_slots = vec![0];
        wb_fb.attrs.while_cond_slot = Some(1);
        wb_fb.attrs.sub_computations = vec![Vec::new(), Vec::new()];
        let prog_w_fb = make_program(vec![wb_fb], Vec::new(), Vec::new());
        let outs_w_fb = vm.execute_compiled_program_typed_slots(
            &prog_w_fb,
            vec![
                TypedRegisterSlot::I32(vec![9]),
                TypedRegisterSlot::Bytes(vec![0]),
            ],
            1,
        );
        assert_eq!(outs_w_fb.len(), 1);

        let mut chip = MultiCoreChipVmState::new(TpuGeneration::V6e, 1024);
        assert_eq!(chip.generation, TpuGeneration::V6e);
        assert!(
            chip.execute_spmd_and_sparse_program(&prog_empty_fb, &[], &[])
                .is_err()
        );

        // Exercise large parallel F32 Iota (>= 262_144), F32 Rem (equal & scalar-broadcast), and Pred binary ops
        let mk_sh = |et: ElementType, dims: Vec<i64>| Shape {
            element_type: et,
            dynamic_dims: vec![false; dims.len()],
            layout: MemoryLayout::default_tpu_tiled(dims.len()),
            dims,
        };
        let mut pool = ExecutionScratchPool::default();
        let mut big_iota = make_bundle(TpuOpCode::Iota, &[], 0);
        big_iota.attrs.output_shape = Some(mk_sh(ElementType::F32, vec![262_144]));
        let mut regs_big = vec![TypedRegisterSlot::Bytes(Vec::new()); 4];
        assert!(vm.try_step_typed_bundle(&big_iota, ElementType::F32, &mut regs_big, &mut pool));
        let big_slice = regs_big
            .first()
            .map_or(&[][..], TypedRegisterSlot::as_f32_slice);
        assert_eq!(big_slice.len(), 262_144);
        let bf16_big = crate::hal::emulator::simd_microkernels::convert_f32_bytes_to_bf16_fast(
            bytemuck::cast_slice::<f32, u8>(big_slice),
        );
        assert_eq!(bf16_big.len(), 262_144 * 2);

        let mut regs_pred = vec![
            TypedRegisterSlot::Bytes(vec![0, 1, 0, 1]),
            TypedRegisterSlot::Bytes(vec![1, 1, 0, 0]),
            TypedRegisterSlot::Bytes(vec![1]),
            TypedRegisterSlot::Bytes(vec![1, 0]),
            TypedRegisterSlot::F32(vec![7.5, -5.5]),
            TypedRegisterSlot::F32(vec![3.0, 2.0]),
            TypedRegisterSlot::F32(vec![2.0]),
            TypedRegisterSlot::Bytes(Vec::new()),
        ];
        for (op, dir) in [
            (TpuOpCode::CompareEq, "EQ"),
            (TpuOpCode::CompareEq, "NE"),
            (TpuOpCode::CompareLt, "LE"),
            (TpuOpCode::CompareGt, "GE"),
            (TpuOpCode::CompareLt, "LT"),
            (TpuOpCode::CompareGt, "GT"),
            (TpuOpCode::And, ""),
            (TpuOpCode::Or, ""),
            (TpuOpCode::XorBytes, ""),
        ] {
            let mut b_eq = make_bundle(op, &[0, 1], 7);
            b_eq.attrs.input_shapes = vec![
                mk_sh(ElementType::Pred, vec![4]),
                mk_sh(ElementType::Pred, vec![4]),
            ];
            b_eq.attrs.output_shape = Some(mk_sh(ElementType::Pred, vec![4]));
            b_eq.attrs.comparison_direction = String::from(dir);
            assert!(vm.try_step_typed_bundle(&b_eq, ElementType::Pred, &mut regs_pred, &mut pool));
        }
        let mut b_pred_splat = make_bundle(TpuOpCode::And, &[0, 2], 7);
        b_pred_splat.attrs.input_shapes = vec![
            mk_sh(ElementType::Pred, vec![4]),
            mk_sh(ElementType::Pred, vec![1]),
        ];
        b_pred_splat.attrs.output_shape = Some(mk_sh(ElementType::Pred, vec![4]));
        assert!(vm.try_step_typed_bundle(
            &b_pred_splat,
            ElementType::Pred,
            &mut regs_pred,
            &mut pool
        ));

        let mut b_pred_mis = make_bundle(TpuOpCode::And, &[0, 3], 7);
        b_pred_mis.attrs.input_shapes = vec![
            mk_sh(ElementType::Pred, vec![4]),
            mk_sh(ElementType::Pred, vec![2]),
        ];
        b_pred_mis.attrs.output_shape = Some(mk_sh(ElementType::Pred, vec![4]));
        assert!(!vm.try_step_typed_bundle(
            &b_pred_mis,
            ElementType::Pred,
            &mut regs_pred,
            &mut pool
        ));

        for rhs_slot in [5_usize, 6_usize] {
            let mut b_rem = make_bundle(TpuOpCode::Rem, &[4, rhs_slot], 7);
            b_rem.attrs.input_shapes = vec![
                mk_sh(ElementType::F32, vec![2]),
                mk_sh(ElementType::F32, vec![if rhs_slot == 5 { 2 } else { 1 }]),
            ];
            b_rem.attrs.output_shape = Some(mk_sh(ElementType::F32, vec![2]));
            assert!(vm.try_step_typed_bundle(&b_rem, ElementType::F32, &mut regs_pred, &mut pool));
        }
    }

    /// Verifies `xla_tpu_rem_f32` edge cases, `copy_bytes_parallel_fast` (`>= 8 MiB` & `< 8 MiB`),
    /// and multi-threaded `>= 262_144`-element `BroadcastInDim`, `Compare*`, `Select`, and `F32` binary ops.
    #[test]
    fn test_parallel_f32_ops_and_xla_tpu_rem_f32() {
        let mk_sh = |et: ElementType, dims: Vec<i64>| Shape {
            element_type: et,
            dynamic_dims: vec![false; dims.len()],
            layout: MemoryLayout::default_tpu_tiled(dims.len()),
            dims,
        };
        assert!((xla_tpu_rem_f32(10.0, 3.0) - 1.0).abs() < 1.0e-6);
        assert!(xla_tpu_rem_f32(10.0, 0.0).is_nan());
        assert!(xla_tpu_rem_f32(f32::INFINITY, 3.0).is_nan());
        assert!((xla_tpu_rem_f32(1.0e-32, 1.0e-31) - (1.0e-32_f32 % 1.0e-31_f32)).abs() < 1.0e-35);
        assert!(xla_tpu_rem_f32(f32::MAX, 1.0e-10).is_finite());
        // Check large integer multiple wrapping (`16383 * 16384 % 25` on TPU VPU)
        let r_large = xla_tpu_rem_f32(16_383.0 * 16_384.0, 25.0);
        assert!(r_large.abs() < 25.0);

        let mut empty_dst = [0_u8; 0];
        copy_bytes_parallel_fast(&[], &mut empty_dst);
        let big_len = PARALLEL_MEMCPY_THRESHOLD_BYTES + 4096;
        let big_src = vec![0x5A_u8; big_len];
        let mut big_dst = vec![0_u8; big_len];
        copy_bytes_parallel_fast(&big_src, &mut big_dst);
        assert_eq!(big_dst.first().copied(), Some(0x5A));
        assert_eq!(big_dst.last().copied(), Some(0x5A));

        let mut pool = ExecutionScratchPool::new();
        let slot_big_b = TypedRegisterSlot::Bytes(big_src);
        let pooled_b = slot_big_b.to_le_bytes_pooled(&mut pool);
        assert_eq!(pooled_b.len(), big_len);
        let slot_big_f = TypedRegisterSlot::F32(vec![1.5_f32; big_len / 4]);
        let pooled_f = slot_big_f.to_le_bytes_pooled(&mut pool);
        assert_eq!(pooled_f.len(), big_len);

        let n_par = 262_144_usize;
        let n_i64 = 262_144_i64;
        let mut vm = TpuCoreVmState::new();
        let mut regs = vec![
            TypedRegisterSlot::F32(vec![2.5_f32]),
            TypedRegisterSlot::F32(vec![3.0_f32; n_par]),
            TypedRegisterSlot::Bytes(vec![1_u8; n_par]),
            TypedRegisterSlot::default(),
        ];

        let mut b_bcast = make_bundle(TpuOpCode::BroadcastInDim, &[0], 3);
        b_bcast.attrs.input_shapes = vec![mk_sh(ElementType::F32, vec![1])];
        b_bcast.attrs.output_shape = Some(mk_sh(ElementType::F32, vec![n_i64]));
        assert!(vm.try_step_typed_bundle(&b_bcast, ElementType::F32, &mut regs, &mut pool));

        for (lhs_s, rhs_s) in [(3_usize, 1_usize), (3_usize, 0_usize)] {
            let mut b_add = make_bundle(TpuOpCode::AddF32, &[lhs_s, rhs_s], 3);
            b_add.attrs.input_shapes = vec![
                mk_sh(ElementType::F32, vec![n_i64]),
                mk_sh(ElementType::F32, vec![if rhs_s == 1 { n_i64 } else { 1 }]),
            ];
            b_add.attrs.output_shape = Some(mk_sh(ElementType::F32, vec![n_i64]));
            assert!(vm.try_step_typed_bundle(&b_add, ElementType::F32, &mut regs, &mut pool));
        }

        for (op, dir) in [
            (TpuOpCode::CompareEq, "EQ"),
            (TpuOpCode::CompareEq, "NE"),
            (TpuOpCode::CompareLt, "LT"),
            (TpuOpCode::CompareLt, "LE"),
            (TpuOpCode::CompareGt, "GT"),
            (TpuOpCode::CompareGt, "GE"),
        ] {
            let mut b_cmp = make_bundle(op, &[1, 0], 2);
            b_cmp.attrs.comparison_direction = String::from(dir);
            b_cmp.attrs.input_shapes = vec![
                mk_sh(ElementType::F32, vec![n_i64]),
                mk_sh(ElementType::F32, vec![1]),
            ];
            b_cmp.attrs.output_shape = Some(mk_sh(ElementType::Pred, vec![n_i64]));
            assert!(vm.try_step_typed_bundle(&b_cmp, ElementType::F32, &mut regs, &mut pool));
        }

        let mut b_sel = make_bundle(TpuOpCode::Select, &[2, 1, 0], 3);
        b_sel.attrs.input_shapes = vec![
            mk_sh(ElementType::Pred, vec![n_i64]),
            mk_sh(ElementType::F32, vec![n_i64]),
            mk_sh(ElementType::F32, vec![1]),
        ];
        b_sel.attrs.output_shape = Some(mk_sh(ElementType::F32, vec![n_i64]));
        assert!(vm.try_step_typed_bundle(&b_sel, ElementType::F32, &mut regs, &mut pool));

        // Parallel S32/U32 Iota, Convert, binary, Compare*, and S32/U32/Pred Select
        let run_par_s32_u32_ops =
            |vm: &mut TpuCoreVmState,
             regs: &mut Vec<TypedRegisterSlot>,
             pool: &mut ExecutionScratchPool| {
                for et in [ElementType::S32, ElementType::U32] {
                    let mut b_io = make_bundle(TpuOpCode::Iota, &[], 3);
                    b_io.attrs.output_shape = Some(mk_sh(et, vec![n_i64]));
                    assert!(vm.try_step_typed_bundle(&b_io, et, regs, pool));

                    let mut b_cv = make_bundle(TpuOpCode::Convert, &[3], 1);
                    b_cv.attrs.input_shapes = vec![mk_sh(et, vec![n_i64])];
                    b_cv.attrs.output_shape = Some(mk_sh(ElementType::F32, vec![n_i64]));
                    assert!(vm.try_step_typed_bundle(&b_cv, ElementType::F32, regs, pool));
                }

                if let Some(r0) = regs.get_mut(0) {
                    *r0 = TypedRegisterSlot::I32(vec![17_i32]);
                }
                let mut b_io_s32 = make_bundle(TpuOpCode::Iota, &[], 1);
                b_io_s32.attrs.output_shape = Some(mk_sh(ElementType::S32, vec![n_i64]));
                assert!(vm.try_step_typed_bundle(&b_io_s32, ElementType::S32, regs, pool));

                for (lhs_s, rhs_s) in [(1_usize, 1_usize), (1_usize, 0_usize)] {
                    let mut b_rem = make_bundle(TpuOpCode::Rem, &[lhs_s, rhs_s], 3);
                    b_rem.attrs.input_shapes = vec![
                        mk_sh(ElementType::S32, vec![n_i64]),
                        mk_sh(ElementType::S32, vec![if rhs_s == 1 { n_i64 } else { 1 }]),
                    ];
                    b_rem.attrs.output_shape = Some(mk_sh(ElementType::S32, vec![n_i64]));
                    assert!(vm.try_step_typed_bundle(&b_rem, ElementType::S32, regs, pool));
                }

                let mut b_cmp_s32 = make_bundle(TpuOpCode::CompareLt, &[1, 0], 2);
                b_cmp_s32.attrs.comparison_direction = String::from("LT");
                b_cmp_s32.attrs.input_shapes = vec![
                    mk_sh(ElementType::S32, vec![n_i64]),
                    mk_sh(ElementType::S32, vec![1]),
                ];
                b_cmp_s32.attrs.output_shape = Some(mk_sh(ElementType::Pred, vec![n_i64]));
                assert!(vm.try_step_typed_bundle(&b_cmp_s32, ElementType::S32, regs, pool));

                let mut b_sel_s32 = make_bundle(TpuOpCode::Select, &[2, 1, 0], 3);
                b_sel_s32.attrs.input_shapes = vec![
                    mk_sh(ElementType::Pred, vec![n_i64]),
                    mk_sh(ElementType::S32, vec![n_i64]),
                    mk_sh(ElementType::S32, vec![1]),
                ];
                b_sel_s32.attrs.output_shape = Some(mk_sh(ElementType::S32, vec![n_i64]));
                assert!(vm.try_step_typed_bundle(&b_sel_s32, ElementType::S32, regs, pool));
            };
        run_par_s32_u32_ops(&mut vm, &mut regs, &mut pool);

        let mut small_regs = vec![
            TypedRegisterSlot::Bytes(vec![1_u8, 0_u8]),
            TypedRegisterSlot::I32(vec![10_i32, 20_i32]),
            TypedRegisterSlot::I32(vec![30_i32]),
            TypedRegisterSlot::U32(vec![11_u32, 22_u32]),
            TypedRegisterSlot::U32(vec![33_u32]),
            TypedRegisterSlot::Bytes(vec![0_u8, 1_u8]),
            TypedRegisterSlot::default(),
        ];
        let mut sel_signed = make_bundle(TpuOpCode::Select, &[0, 1, 2], 6);
        sel_signed.attrs.output_shape = Some(mk_sh(ElementType::S32, vec![2]));
        assert!(vm.try_step_typed_bundle(
            &sel_signed,
            ElementType::S32,
            &mut small_regs,
            &mut pool
        ));
        assert_eq!(
            small_regs.get(6).map(TypedRegisterSlot::as_i32_slice),
            Some(&[10_i32, 30_i32][..])
        );

        let mut sel_unsigned = make_bundle(TpuOpCode::Select, &[0, 3, 4], 6);
        sel_unsigned.attrs.output_shape = Some(mk_sh(ElementType::U32, vec![2]));
        assert!(vm.try_step_typed_bundle(
            &sel_unsigned,
            ElementType::U32,
            &mut small_regs,
            &mut pool
        ));
        assert_eq!(
            small_regs.get(6).map(TypedRegisterSlot::as_u32_slice),
            Some(&[11_u32, 33_u32][..])
        );

        let mut sel_bool = make_bundle(TpuOpCode::Select, &[0, 5, 0], 6);
        sel_bool.attrs.output_shape = Some(mk_sh(ElementType::Pred, vec![2]));
        assert!(vm.try_step_typed_bundle(&sel_bool, ElementType::Pred, &mut small_regs, &mut pool));
        assert_eq!(
            small_regs.get(6).map(TypedRegisterSlot::as_bytes_slice),
            Some(&[0_u8, 0_u8][..])
        );
    }

    /// Exercises `take_zeroed_*` undersized re-push, `>= 8 MiB` parallel memcpy & pooled serialization,
    /// `xla_tpu_rem_f32` edge cases, typed FP8/BF16/FlashAttention/SlicedDiagonalDot, and borrowed slices.
    #[test]
    #[allow(clippy::similar_names)]
    fn test_vm_remaining_parallel_and_borrowed_slice_paths() -> LibTpuResult<()> {
        use crate::compiler::opcode::{
            FlashAttentionFusionAttr, SlicedDiagonalDotAttr, SparseCoreEmbeddingUpdateAttr,
        };
        use crate::types::{AccumulationTreeOrder, AttentionMaskKind, GqaHeadRatio};

        // 1. `take_zeroed_{bytes,f32,i32,u32}` undersized re-push & exact reuse
        let mut pool = ExecutionScratchPool::new();
        pool.recycle_bytes(Vec::with_capacity(8));
        assert_eq!(pool.take_zeroed_bytes(64).len(), 64);
        pool.recycle_bytes(Vec::with_capacity(128));
        assert_eq!(pool.take_zeroed_bytes(32).len(), 32);

        pool.recycle_f32(Vec::with_capacity(8));
        assert_eq!(pool.take_zeroed_f32(64).len(), 64);
        pool.recycle_f32(Vec::with_capacity(128));
        assert_eq!(pool.take_zeroed_f32(32).len(), 32);

        pool.recycle_i32(Vec::with_capacity(8));
        assert_eq!(pool.take_zeroed_i32(64).len(), 64);
        pool.recycle_i32(Vec::with_capacity(128));
        assert_eq!(pool.take_zeroed_i32(32).len(), 32);

        pool.recycle_u32(Vec::with_capacity(8));
        assert_eq!(pool.take_zeroed_u32(64).len(), 64);
        pool.recycle_u32(Vec::with_capacity(128));
        assert_eq!(pool.take_zeroed_u32(32).len(), 32);

        // 2. `copy_bytes_parallel_fast` (`0` bytes & `>= 8 MiB`) and `to_le_bytes_pooled` `>= 8 MiB`
        copy_bytes_parallel_fast(&[], &mut []);
        let big_elems = PARALLEL_MEMCPY_THRESHOLD_BYTES / 4;
        for big_slot in [
            TypedRegisterSlot::Bytes(vec![7_u8; PARALLEL_MEMCPY_THRESHOLD_BYTES]),
            TypedRegisterSlot::F32(vec![1.0_f32; big_elems]),
            TypedRegisterSlot::I32(vec![-3_i32; big_elems]),
            TypedRegisterSlot::U32(vec![5_u32; big_elems]),
        ] {
            let out_b = big_slot.to_le_bytes_pooled(&mut pool);
            assert_eq!(out_b.len(), PARALLEL_MEMCPY_THRESHOLD_BYTES);
            pool.recycle_bytes(out_b);
        }

        // 3. `xla_tpu_rem_f32`: non-finite, `ay < 1e-30`, `!q.is_finite()`, and `r.abs() >= ay` (`7.0 % 7.0`)
        assert!(xla_tpu_rem_f32(f32::NAN, 2.0).is_nan());
        assert!(xla_tpu_rem_f32(2.0, 0.0).is_nan());
        assert_eq!(xla_tpu_rem_f32(0.0, 1.0e-35_f32), 0.0_f32);
        let _ = xla_tpu_rem_f32(1.0e30_f32, 1.0e-20_f32);
        assert_eq!(xla_tpu_rem_f32(7.0_f32, 7.0_f32), 0.0_f32);
        assert_eq!(xla_tpu_rem_f32(5.5_f32, 2.0_f32), 1.5_f32);

        // 4. `try_step_typed_bundle`: `Convert` (FP8/BF16 <-> F32 & U32<->S32 fail), scalar `BroadcastInDim`
        //    (`F32` parallel 0.0 & 2.5, `U32`/`S32`/`Pred` 0 & non-zero, `F64` false), parallel `S32`/`Pred`/`F32`
        //    binary/compare, `Select` guard failures, `FlashAttentionFused`, and `SlicedDiagonalDot`
        let mut vm = TpuCoreVmState::new();
        let n_par = 262_144_usize;
        let n_i64 = i64::try_from(n_par).unwrap_or(262_144);
        let mut cv_regs = vec![
            TypedRegisterSlot::Bytes(vec![0x00, 0x3F, 0x80, 0x3F]),
            TypedRegisterSlot::F32(vec![1.0_f32, -2.0_f32]),
            TypedRegisterSlot::Bytes(vec![1_u8, 2_u8, 3_u8]), // invalid 3-byte for U32<->S32
            TypedRegisterSlot::default(),
        ];
        for (in_et, out_et, slot, expected) in [
            (ElementType::Bf16, ElementType::F32, 0_usize, true),
            (ElementType::F8E4M3Fn, ElementType::F32, 0, true),
            (ElementType::F8E5M2, ElementType::F32, 0, true),
            (ElementType::F32, ElementType::Bf16, 1, true),
            (ElementType::F32, ElementType::Bf16, 0, true),
            (ElementType::F32, ElementType::F8E4M3Fn, 1, true),
            (ElementType::Bf16, ElementType::F8E4M3Fn, 0, true),
            (ElementType::U32, ElementType::S32, 2, false),
        ] {
            let mut b = make_bundle(TpuOpCode::Convert, &[slot], 3);
            b.attrs.input_shapes = vec![make_shape(in_et, &[2])];
            b.attrs.output_shape = Some(make_shape(out_et, &[2]));
            assert_eq!(
                vm.try_step_typed_bundle(&b, out_et, &mut cv_regs, &mut pool),
                expected
            );
        }

        let mut bc_regs = vec![
            TypedRegisterSlot::F32(vec![0.0_f32]),
            TypedRegisterSlot::F32(vec![2.5_f32]),
            TypedRegisterSlot::U32(vec![0_u32]),
            TypedRegisterSlot::U32(vec![7_u32]),
            TypedRegisterSlot::I32(vec![0_i32]),
            TypedRegisterSlot::I32(vec![-5_i32]),
            TypedRegisterSlot::Bytes(vec![0_u8]),
            TypedRegisterSlot::Bytes(vec![1_u8]),
            TypedRegisterSlot::F64(vec![1.0_f64]),
            TypedRegisterSlot::default(),
        ];
        for (et, slot, count, ok) in [
            (ElementType::F32, 0_usize, n_i64, true),
            (ElementType::F32, 1, n_i64, true),
            (ElementType::F32, 0, 8, true),
            (ElementType::F32, 1, 8, true),
            (ElementType::U32, 2, 8, true),
            (ElementType::U32, 3, 8, true),
            (ElementType::S32, 4, 8, true),
            (ElementType::S32, 5, 8, true),
            (ElementType::Pred, 6, 8, true),
            (ElementType::Pred, 7, 8, true),
            (ElementType::F64, 8, 8, false),
        ] {
            let mut b = make_bundle(TpuOpCode::BroadcastInDim, &[slot], 9);
            b.attrs.input_shapes = vec![make_shape(et, &[1])];
            b.attrs.output_shape = Some(make_shape(et, &[count]));
            assert_eq!(
                vm.try_step_typed_bundle(&b, et, &mut bc_regs, &mut pool),
                ok
            );
        }

        // Parallel `S32` same-len binary & `Compare*` (`NE`, `LE`, `GE`, `EQ`, `LT`, `GT`),
        // parallel `Pred` (`same_len` & broadcast `CompareLt` + `And`/`Or`/`XorBytes`),
        // and parallel `F32` scalar-broadcast binary (`[262_144, 1]`)
        let mut par_regs = vec![
            TypedRegisterSlot::I32(vec![3_i32; n_par]),
            TypedRegisterSlot::I32(vec![2_i32; n_par]),
            TypedRegisterSlot::Bytes(vec![1_u8; n_par]),
            TypedRegisterSlot::Bytes(vec![0_u8; n_par]),
            TypedRegisterSlot::Bytes(vec![1_u8]),
            TypedRegisterSlot::F32(vec![4.0_f32; n_par]),
            TypedRegisterSlot::F32(vec![2.0_f32]),
            TypedRegisterSlot::default(),
        ];
        let mut b_s32_same = make_bundle(TpuOpCode::AddS32, &[0, 1], 7);
        b_s32_same.attrs.input_shapes = vec![
            make_shape(ElementType::S32, &[n_i64]),
            make_shape(ElementType::S32, &[n_i64]),
        ];
        b_s32_same.attrs.output_shape = Some(make_shape(ElementType::S32, &[n_i64]));
        assert!(vm.try_step_typed_bundle(&b_s32_same, ElementType::S32, &mut par_regs, &mut pool));

        for (cop, cdir) in [
            (TpuOpCode::CompareEq, "NE"),
            (TpuOpCode::CompareEq, "LE"),
            (TpuOpCode::CompareEq, "GE"),
            (TpuOpCode::CompareEq, "EQ"),
            (TpuOpCode::CompareLt, "LT"),
            (TpuOpCode::CompareGt, "GT"),
        ] {
            let mut bc = make_bundle(cop, &[0, 1], 7);
            bc.attrs.comparison_direction = String::from(cdir);
            bc.attrs.input_shapes = vec![
                make_shape(ElementType::S32, &[n_i64]),
                make_shape(ElementType::S32, &[n_i64]),
            ];
            bc.attrs.output_shape = Some(make_shape(ElementType::Pred, &[n_i64]));
            assert!(vm.try_step_typed_bundle(&bc, ElementType::Pred, &mut par_regs, &mut pool));
        }

        for (pop, rhs_slot, rhs_len) in [
            (TpuOpCode::And, 3_usize, n_i64),
            (TpuOpCode::Or, 4, 1),
            (TpuOpCode::XorBytes, 3, n_i64),
            (TpuOpCode::CompareLt, 4, 1),
        ] {
            let mut bp = make_bundle(pop, &[2, rhs_slot], 7);
            bp.attrs.input_shapes = vec![
                make_shape(ElementType::Pred, &[n_i64]),
                make_shape(ElementType::Pred, &[rhs_len]),
            ];
            bp.attrs.output_shape = Some(make_shape(ElementType::Pred, &[n_i64]));
            assert!(vm.try_step_typed_bundle(&bp, ElementType::Pred, &mut par_regs, &mut pool));
        }

        let mut bf_bcast = make_bundle(TpuOpCode::AddF32, &[5, 6], 7);
        bf_bcast.attrs.input_shapes = vec![
            make_shape(ElementType::F32, &[n_i64]),
            make_shape(ElementType::F32, &[1]),
        ];
        bf_bcast.attrs.output_shape = Some(make_shape(ElementType::F32, &[n_i64]));
        assert!(vm.try_step_typed_bundle(&bf_bcast, ElementType::F32, &mut par_regs, &mut pool));

        // `Select` guard rejections across `S32`, `U32`, `Pred`, and `F32`
        let mut bad_sel_regs = vec![
            TypedRegisterSlot::Bytes(vec![1_u8, 0_u8]),
            TypedRegisterSlot::F64(vec![1.0_f64]), // unpromotable to i32/u32/f32
            TypedRegisterSlot::I32(vec![1, 2, 3]),
            TypedRegisterSlot::U32(vec![1, 2, 3]),
            TypedRegisterSlot::Bytes(vec![1, 0, 1]),
            TypedRegisterSlot::F32(vec![1.0, 2.0, 3.0]),
            TypedRegisterSlot::default(),
        ];
        for (et, s1, s2) in [
            (ElementType::S32, 1_usize, 2_usize),
            (ElementType::S32, 2, 2), // cond len 2 != vals len 3
            (ElementType::U32, 1, 3),
            (ElementType::U32, 3, 3),
            (ElementType::Pred, 4, 4),
            (ElementType::F32, 1, 5),
            (ElementType::F32, 5, 5),
        ] {
            let mut b_bad = make_bundle(TpuOpCode::Select, &[0, s1, s2], 6);
            b_bad.attrs.output_shape = Some(make_shape(et, &[2]));
            assert!(!vm.try_step_typed_bundle(&b_bad, et, &mut bad_sel_regs, &mut pool));
        }

        // `FlashAttentionFused` and `SlicedDiagonalDot` in `try_step_typed_bundle`
        let mut fa_regs = vec![
            TypedRegisterSlot::F32(vec![0.5_f32; 4]),
            TypedRegisterSlot::Bytes(ElementType::Bf16.pack_from_f64_slice(&[0.5; 4])),
            TypedRegisterSlot::Bytes(vec![1_u8; 4]),
            TypedRegisterSlot::default(),
        ];
        let mut b_fa = make_bundle(TpuOpCode::FlashAttentionFused, &[0, 1, 1, 2], 3);
        b_fa.attrs.flash_attention = Some(FlashAttentionFusionAttr {
            batch_size: 1,
            num_q_heads: 1,
            num_kv_heads: 1,
            gqa_ratio: GqaHeadRatio(1),
            q_seq_len: 2,
            kv_seq_len: 2,
            head_dim: 2,
            scale_bits: 0.5_f32.to_bits(),
            mask_kind: AttentionMaskKind::ExplicitBooleanMask,
            quantize_probs_bf16: false,
        });
        b_fa.attrs.input_shapes = vec![
            make_shape(ElementType::F32, &[1, 1, 2, 2]),
            make_shape(ElementType::Bf16, &[1, 1, 2, 2]),
            make_shape(ElementType::Bf16, &[1, 1, 2, 2]),
            make_shape(ElementType::Pred, vec![2, 2].as_slice()),
        ];
        b_fa.attrs.output_shape = Some(make_shape(ElementType::F32, &[1, 1, 2, 2]));
        assert!(vm.try_step_typed_bundle(&b_fa, ElementType::F32, &mut fa_regs, &mut pool));

        let mut b_sd = make_bundle(TpuOpCode::SlicedDiagonalDot, &[0, 0], 3);
        b_sd.attrs.sliced_diagonal_dot = Some(SlicedDiagonalDotAttr {
            rows_m: 2,
            inner_k: 2,
            cols_n: 2,
            diag_start: 0,
            diag_count: 2,
            diag_stride: 1,
            lhs_quantize_fp8_e4m3: false,
            rhs_quantize_fp8_e4m3: false,
            tree_order: AccumulationTreeOrder::SystolicTile128,
        });
        b_sd.attrs.input_shapes = vec![
            make_shape(ElementType::F32, &[2, 2]),
            make_shape(ElementType::F32, &[2, 2]),
        ];
        b_sd.attrs.output_shape = Some(make_shape(ElementType::F32, &[2]));
        assert!(vm.try_step_typed_bundle(&b_sd, ElementType::F32, &mut fa_regs, &mut pool));

        // 5. `can_execute_program_with_borrowed_slices`, `execute_compiled_program_borrowed_slices`,
        //    and `validate_program_embedding_bounds`
        let empty_prog = make_program(
            Vec::new(),
            vec![0],
            vec![make_shape(ElementType::F32, &[4])],
        );
        assert!(!TpuCoreVmState::can_execute_program_with_borrowed_slices(
            &empty_prog
        ));
        assert_eq!(
            vm.execute_compiled_program_borrowed_slices(&empty_prog, &[&[1_u8, 2, 3, 4]], 2)?
                .len(),
            2
        );

        for (op, in_et, out_et, expected) in [
            (TpuOpCode::Iota, ElementType::F32, ElementType::F32, true),
            (TpuOpCode::Iota, ElementType::F64, ElementType::F64, false),
            (
                TpuOpCode::DotGeneralF32,
                ElementType::F32,
                ElementType::F32,
                true,
            ),
            (
                TpuOpCode::Convert,
                ElementType::F32,
                ElementType::Bf16,
                true,
            ),
            (TpuOpCode::Convert, ElementType::S32, ElementType::F32, true),
            (
                TpuOpCode::Convert,
                ElementType::S32,
                ElementType::S64,
                false,
            ),
            (TpuOpCode::AddF32, ElementType::F32, ElementType::F32, true),
            (TpuOpCode::Sine, ElementType::F32, ElementType::F32, true),
            (
                TpuOpCode::Threefry2x32Fused,
                ElementType::U32,
                ElementType::F32,
                true,
            ),
            (
                TpuOpCode::BitcastConvert,
                ElementType::U32,
                ElementType::F32,
                true,
            ),
            (
                TpuOpCode::Transpose,
                ElementType::F32,
                ElementType::F32,
                true,
            ),
            (
                TpuOpCode::Transpose,
                ElementType::S4,
                ElementType::S4,
                false,
            ),
        ] {
            let mut b = make_bundle(op, &[0, 0], 1);
            b.attrs.input_shapes = vec![make_shape(in_et, &[32])];
            b.attrs.output_shape = Some(make_shape(out_et, &[32]));
            let p = make_program(vec![b], vec![1], vec![make_shape(out_et, &[32])]);
            assert_eq!(
                TpuCoreVmState::can_execute_program_with_borrowed_slices(&p),
                expected
            );
        }

        // `Identity` `Cow::Borrowed` with `>= 8 MiB` output (`clone_fast` parallel memcpy) + `AddF32` `Cow::Owned`
        let id_big_len = PARALLEL_MEMCPY_THRESHOLD_BYTES;
        let mut b_id_big = make_bundle(TpuOpCode::Identity, &[0], 1);
        b_id_big.attrs.output_shape = Some(make_shape(
            ElementType::U8,
            &[i64::try_from(id_big_len).unwrap_or(1)],
        ));
        let prog_id_big = make_program(
            vec![b_id_big],
            vec![1],
            vec![make_shape(
                ElementType::U8,
                &[i64::try_from(id_big_len).unwrap_or(1)],
            )],
        );
        let big_in_bytes = vec![0xAB_u8; id_big_len];
        let borrowed_big_out =
            vm.execute_compiled_program_borrowed_slices(&prog_id_big, &[&big_in_bytes], 1)?;
        assert_eq!(borrowed_big_out.first().map(Vec::len), Some(id_big_len));

        let b_owned = make_bundle(TpuOpCode::AddF32, &[0, 0], 1);
        let prog_owned = make_program(
            vec![b_owned],
            vec![1],
            vec![make_shape(ElementType::F32, &[1])],
        );
        assert_eq!(
            vm.execute_compiled_program_borrowed_slices(
                &prog_owned,
                &[&1.0_f32.to_le_bytes()],
                1,
            )?
            .len(),
            1
        );

        // `SparseCoreEmbeddingUpdateFused` in `execute_compiled_program_borrowed_slices` & `validate_program_embedding_bounds`
        let mut b_sc = make_bundle(TpuOpCode::SparseCoreEmbeddingUpdateFused, &[0, 1, 2, 3], 4);
        let b_sc_no_attr = b_sc.clone();
        b_sc.attrs.sparsecore_embedding_update = Some(Box::new(SparseCoreEmbeddingUpdateAttr {
            table_rows: 4,
            feature_width: 2,
            scatter_overwrite: false,
            has_probe_gather: true,
            probe_col_start: 0,
            probe_col_limit: 2,
            probe_col_stride: 1,
        }));
        b_sc.attrs.input_shapes = vec![
            make_shape(ElementType::F32, &[4, 2]),
            make_shape(ElementType::S32, &[1, 1]),
            make_shape(ElementType::F32, &[1, 2]),
            make_shape(ElementType::S32, &[1, 1]),
        ];
        let prog_sc = make_program(
            vec![
                make_bundle(TpuOpCode::Identity, &[0], 0),
                b_sc_no_attr,
                b_sc,
            ],
            vec![4],
            vec![make_shape(ElementType::F32, &[1, 2])],
        );
        assert!(TpuCoreVmState::can_execute_program_with_borrowed_slices(
            &prog_sc
        ));
        let tbl_b = vec![0_u8; 32];
        let upd_b = vec![0_u8; 8];
        let ok_b = 1_i32.to_le_bytes();
        let bad_b = 9_i32.to_le_bytes();
        TpuCoreVmState::validate_program_embedding_bounds(
            &prog_sc,
            &[&tbl_b, &ok_b, &upd_b, &ok_b],
        )?;
        assert!(
            TpuCoreVmState::validate_program_embedding_bounds(
                &prog_sc,
                &[&tbl_b, &bad_b, &upd_b, &ok_b],
            )
            .is_err()
        );
        assert!(
            TpuCoreVmState::validate_program_embedding_bounds(
                &prog_sc,
                &[&tbl_b, &ok_b, &upd_b, &bad_b],
            )
            .is_err()
        );
        assert_eq!(
            vm.execute_compiled_program_borrowed_slices(
                &prog_sc,
                &[&tbl_b, &ok_b, &upd_b, &ok_b],
                1,
            )?
            .len(),
            1
        );
        assert!(
            vm.execute_compiled_program_borrowed_slices(
                &prog_sc,
                &[&tbl_b, &bad_b, &upd_b, &ok_b],
                1,
            )
            .is_err()
        );

        // Exercise remaining `xla_tpu_rem_f32`, VLIW untyped `ReduceMax`/`ReduceMin`/`Select`,
        // typed guard fallbacks, `Select` parallel `c == 0` branch, and negative/partial embedding bounds.
        assert!(xla_tpu_rem_f32(1.0_f32, f32::INFINITY).is_finite());
        assert_eq!(xla_tpu_rem_f32(2_686_976.0_f32, 41.0_f32), 0.0_f32);

        // Untyped `step_vliw_bundle` (`ReduceMax`, `ReduceMin`, and `Select` with `a == 0.0`)
        let zero16 = [0_u8; 16];
        let one16 = [1_u8; 16];
        vm.vreg_tiles.insert(0, zero16.to_vec());
        vm.vreg_tiles.insert(1, one16.to_vec());
        vm.vreg_tiles.insert(2, zero16.to_vec());
        for ir_b in [
            make_bundle(TpuOpCode::ReduceMax, &[0], 1),
            make_bundle(TpuOpCode::ReduceMin, &[0], 1),
            make_bundle(TpuOpCode::Select, &[0, 1, 2], 3),
        ] {
            let llo_b = crate::compiler::llo::LloBundle::from_ir_bundle(&ir_b)?;
            vm.step_vliw_bundle(&llo_b);
        }

        // `valid_ternary_broadcast_lens` edge cases
        assert_eq!(TpuCoreVmState::valid_ternary_broadcast_lens(0, 0, 0), None);
        assert_eq!(TpuCoreVmState::valid_ternary_broadcast_lens(2, 4, 4), None);
        assert_eq!(TpuCoreVmState::valid_ternary_broadcast_lens(4, 2, 4), None);
        assert_eq!(TpuCoreVmState::valid_ternary_broadcast_lens(4, 4, 2), None);
        assert_eq!(
            TpuCoreVmState::valid_ternary_broadcast_lens(1, 4, 1),
            Some(4)
        );
        assert_eq!(
            TpuCoreVmState::valid_ternary_broadcast_lens(4, 4, 4),
            Some(4)
        );

        // Typed fast-path fallbacks via `try_step_typed_bundle`
        let mut pool = ExecutionScratchPool::default();
        let mut b_conv_fp8_cross = make_bundle(TpuOpCode::Convert, &[0], 1);
        b_conv_fp8_cross.attrs.input_shapes = vec![make_shape(ElementType::F8E5M2, &[2])];
        b_conv_fp8_cross.attrs.output_shape = Some(make_shape(ElementType::F8E4M3Fn, &[2]));
        let mut regs_fp8_cross = vec![
            TypedRegisterSlot::Bytes(vec![0_u8; 2]),
            TypedRegisterSlot::Bytes(Vec::new()),
        ];
        assert!(!vm.try_step_typed_bundle(
            &b_conv_fp8_cross,
            ElementType::F8E4M3Fn,
            &mut regs_fp8_cross,
            &mut pool
        ));
        let mut b_conv_f64 = make_bundle(TpuOpCode::Convert, &[0], 1);
        b_conv_f64.attrs.input_shapes = vec![make_shape(ElementType::F64, &[1])];
        b_conv_f64.attrs.output_shape = Some(make_shape(ElementType::F64, &[1]));
        let mut regs_f64 = vec![
            TypedRegisterSlot::F64(vec![1.0_f64]),
            TypedRegisterSlot::Bytes(Vec::new()),
        ];
        assert!(!vm.try_step_typed_bundle(&b_conv_f64, ElementType::F64, &mut regs_f64, &mut pool));

        let mut b_tr_id = make_bundle(TpuOpCode::Transpose, &[0], 1);
        b_tr_id.attrs.input_shapes = vec![make_shape(ElementType::F32, &[2, 2])];
        b_tr_id.attrs.output_shape = Some(make_shape(ElementType::F32, &[2, 2]));
        b_tr_id.attrs.permutation = vec![0, 1];
        let mut regs_f32_4 = vec![
            TypedRegisterSlot::F32(vec![1.0_f32; 4]),
            TypedRegisterSlot::Bytes(Vec::new()),
        ];
        assert!(!vm.try_step_typed_bundle(&b_tr_id, ElementType::F32, &mut regs_f32_4, &mut pool));

        // `-0.0_f32` scalar `BroadcastInDim` (small `< 262_144` and parallel `>= 262_144`)
        let mut b_bc_small = make_bundle(TpuOpCode::BroadcastInDim, &[0], 1);
        b_bc_small.attrs.input_shapes = vec![make_shape(ElementType::F32, &[1])];
        b_bc_small.attrs.output_shape = Some(make_shape(ElementType::F32, &[4]));
        let mut regs_neg_zero = vec![
            TypedRegisterSlot::F32(vec![-0.0_f32]),
            TypedRegisterSlot::Bytes(Vec::new()),
        ];
        assert!(vm.try_step_typed_bundle(
            &b_bc_small,
            ElementType::F32,
            &mut regs_neg_zero,
            &mut pool
        ));
        let mut b_bc_big = b_bc_small.clone();
        b_bc_big.attrs.output_shape = Some(make_shape(ElementType::F32, &[262_144]));
        assert!(vm.try_step_typed_bundle(
            &b_bc_big,
            ElementType::F32,
            &mut regs_neg_zero,
            &mut pool
        ));

        // 1D->2D `BroadcastInDim` col mismatch (`src.len() != cols`)
        let mut b_bc_col_mis = make_bundle(TpuOpCode::BroadcastInDim, &[0], 1);
        b_bc_col_mis.attrs.input_shapes = vec![make_shape(ElementType::F32, &[3])];
        b_bc_col_mis.attrs.output_shape = Some(make_shape(ElementType::F32, &[2, 4]));
        b_bc_col_mis.attrs.broadcast_dims = vec![1];
        let mut regs_f32_3 = vec![
            TypedRegisterSlot::F32(vec![1.0_f32; 3]),
            TypedRegisterSlot::Bytes(Vec::new()),
        ];
        assert!(!vm.try_step_typed_bundle(
            &b_bc_col_mis,
            ElementType::F32,
            &mut regs_f32_3,
            &mut pool
        ));

        // 1D `Slice` with `stride == 2` + 2D `BF16` `Slice` (valid + short-src + F32 unaligned fallback)
        let mut b_sl_str2 = make_bundle(TpuOpCode::Slice, &[0], 1);
        b_sl_str2.attrs.slice_starts = vec![0];
        b_sl_str2.attrs.slice_limits = vec![4];
        b_sl_str2.attrs.slice_strides = vec![2];
        assert!(!vm.try_step_typed_bundle(
            &b_sl_str2,
            ElementType::F32,
            &mut regs_f32_4,
            &mut pool
        ));
        let mut b_sl_bf16_2d = make_bundle(TpuOpCode::Slice, &[0], 1);
        b_sl_bf16_2d.attrs.input_shapes = vec![make_shape(ElementType::Bf16, &[2, 4])];
        b_sl_bf16_2d.attrs.output_shape = Some(make_shape(ElementType::Bf16, &[2, 2]));
        b_sl_bf16_2d.attrs.slice_starts = vec![0, 1];
        b_sl_bf16_2d.attrs.slice_limits = vec![2, 3];
        b_sl_bf16_2d.attrs.slice_strides = vec![1, 1];
        let mut regs_bf16_2x4 = vec![
            TypedRegisterSlot::Bytes((0_u8..16_u8).collect()),
            TypedRegisterSlot::Bytes(Vec::new()),
        ];
        assert!(vm.try_step_typed_bundle(
            &b_sl_bf16_2d,
            ElementType::Bf16,
            &mut regs_bf16_2x4,
            &mut pool
        ));
        assert_eq!(
            regs_bf16_2x4
                .get(1)
                .map(TypedRegisterSlot::as_le_bytes_slice),
            Some(&[2_u8, 3, 4, 5, 10, 11, 12, 13][..])
        );
        let mut regs_bf16_short = vec![
            TypedRegisterSlot::Bytes(Vec::new()),
            TypedRegisterSlot::Bytes(Vec::new()),
        ];
        assert!(vm.try_step_typed_bundle(
            &b_sl_bf16_2d,
            ElementType::Bf16,
            &mut regs_bf16_short,
            &mut pool
        ));
        assert_eq!(
            regs_bf16_short
                .get(1)
                .map(TypedRegisterSlot::as_le_bytes_slice),
            Some(&[][..])
        );
        let mut b_sl_f32_2d = b_sl_bf16_2d;
        b_sl_f32_2d.attrs.input_shapes = vec![make_shape(ElementType::F32, &[2, 2])];
        b_sl_f32_2d.attrs.output_shape = Some(make_shape(ElementType::F32, &[1, 1]));
        let mut regs_f32_unaligned = vec![
            TypedRegisterSlot::Bytes(vec![1_u8, 2, 3]),
            TypedRegisterSlot::Bytes(Vec::new()),
        ];
        assert!(!vm.try_step_typed_bundle(
            &b_sl_f32_2d,
            ElementType::F32,
            &mut regs_f32_unaligned,
            &mut pool
        ));

        // `Pred` `And` with `lhs.len() == 1, rhs.len() == 4` and incompatible `2 vs 3`
        let mut b_pred_and = make_bundle(TpuOpCode::And, &[0, 1], 2);
        b_pred_and.attrs.input_shapes = vec![
            make_shape(ElementType::Pred, &[1]),
            make_shape(ElementType::Pred, &[4]),
        ];
        b_pred_and.attrs.output_shape = Some(make_shape(ElementType::Pred, &[4]));
        let mut regs_pred_1_4 = vec![
            TypedRegisterSlot::Bytes(vec![1_u8]),
            TypedRegisterSlot::Bytes(vec![1_u8, 0_u8, 1_u8, 0_u8]),
            TypedRegisterSlot::Bytes(Vec::new()),
        ];
        assert!(vm.try_step_typed_bundle(
            &b_pred_and,
            ElementType::Pred,
            &mut regs_pred_1_4,
            &mut pool
        ));
        let mut regs_pred_2_3 = vec![
            TypedRegisterSlot::Bytes(vec![1_u8; 2]),
            TypedRegisterSlot::Bytes(vec![1_u8; 3]),
            TypedRegisterSlot::Bytes(Vec::new()),
        ];
        assert!(!vm.try_step_typed_bundle(
            &b_pred_and,
            ElementType::Pred,
            &mut regs_pred_2_3,
            &mut pool
        ));

        // `DotGeneralF32` rank-3 without batch dims (`lhs_sh.dims.len() != 2`)
        let mut b_dot_r3 = make_bundle(TpuOpCode::DotGeneralF32, &[0, 1], 2);
        b_dot_r3.attrs.input_shapes = vec![
            make_shape(ElementType::F32, &[2, 2, 2]),
            make_shape(ElementType::F32, &[2, 2]),
        ];
        b_dot_r3.attrs.output_shape = Some(make_shape(ElementType::F32, &[2, 2, 2]));
        let mut regs_dot_r3 = vec![
            TypedRegisterSlot::F32(vec![1.0_f32; 8]),
            TypedRegisterSlot::F32(vec![1.0_f32; 4]),
            TypedRegisterSlot::Bytes(Vec::new()),
        ];
        assert!(!vm.try_step_typed_bundle(
            &b_dot_r3,
            ElementType::F32,
            &mut regs_dot_r3,
            &mut pool
        ));

        // Typed `Select` (`S32`/`U32` bad `s2`, `S32`/`U32`/`Pred`/`F32` mismatched lens, parallel `F32` `c == 0`) & `Clamp` `S32` / mismatched lens
        let mut b_sel = make_bundle(TpuOpCode::Select, &[0, 1, 2], 3);
        let mut regs_bad_s2 = vec![
            TypedRegisterSlot::Bytes(vec![1_u8]),
            TypedRegisterSlot::Bytes(vec![0_u8; 4]),
            TypedRegisterSlot::Bytes(vec![0_u8; 1]),
            TypedRegisterSlot::Bytes(Vec::new()),
        ];
        assert!(!vm.try_step_typed_bundle(&b_sel, ElementType::S32, &mut regs_bad_s2, &mut pool));
        let mut regs_bad_u32_s2 = vec![
            TypedRegisterSlot::Bytes(vec![1_u8]),
            TypedRegisterSlot::Bytes(vec![0_u8; 4]),
            TypedRegisterSlot::Bytes(vec![0_u8; 1]),
            TypedRegisterSlot::Bytes(Vec::new()),
        ];
        assert!(!vm.try_step_typed_bundle(
            &b_sel,
            ElementType::U32,
            &mut regs_bad_u32_s2,
            &mut pool
        ));
        let mut regs_mis_i32 = vec![
            TypedRegisterSlot::Bytes(vec![1_u8; 2]),
            TypedRegisterSlot::I32(vec![1_i32; 3]),
            TypedRegisterSlot::I32(vec![2_i32; 3]),
            TypedRegisterSlot::Bytes(Vec::new()),
        ];
        assert!(!vm.try_step_typed_bundle(&b_sel, ElementType::S32, &mut regs_mis_i32, &mut pool));
        let mut regs_mis_u32 = vec![
            TypedRegisterSlot::Bytes(vec![1_u8; 2]),
            TypedRegisterSlot::U32(vec![1_u32; 3]),
            TypedRegisterSlot::U32(vec![2_u32; 3]),
            TypedRegisterSlot::Bytes(Vec::new()),
        ];
        assert!(!vm.try_step_typed_bundle(&b_sel, ElementType::U32, &mut regs_mis_u32, &mut pool));
        let mut regs_mis_pred = vec![
            TypedRegisterSlot::Bytes(vec![1_u8; 2]),
            TypedRegisterSlot::Bytes(vec![1_u8; 3]),
            TypedRegisterSlot::Bytes(vec![0_u8; 3]),
            TypedRegisterSlot::Bytes(Vec::new()),
        ];
        assert!(!vm.try_step_typed_bundle(
            &b_sel,
            ElementType::Pred,
            &mut regs_mis_pred,
            &mut pool
        ));
        let mut regs_par_sel_zero = vec![
            TypedRegisterSlot::Bytes(vec![0_u8; 262_144]),
            TypedRegisterSlot::F32(vec![1.0_f32]),
            TypedRegisterSlot::F32(vec![2.0_f32]),
            TypedRegisterSlot::Bytes(Vec::new()),
        ];
        b_sel.attrs.output_shape = Some(make_shape(ElementType::F32, &[262_144]));
        assert!(vm.try_step_typed_bundle(
            &b_sel,
            ElementType::F32,
            &mut regs_par_sel_zero,
            &mut pool
        ));

        let mut b_clamp = make_bundle(TpuOpCode::Clamp, &[0, 1, 2], 3);
        let mut regs_clamp_s32 = vec![
            TypedRegisterSlot::I32(vec![0_i32]),
            TypedRegisterSlot::I32(vec![1_i32]),
            TypedRegisterSlot::I32(vec![2_i32]),
            TypedRegisterSlot::Bytes(Vec::new()),
        ];
        assert!(!vm.try_step_typed_bundle(
            &b_clamp,
            ElementType::S32,
            &mut regs_clamp_s32,
            &mut pool
        ));
        let mut regs_clamp_mis = vec![
            TypedRegisterSlot::F32(vec![0.0_f32; 2]),
            TypedRegisterSlot::F32(vec![1.0_f32; 3]),
            TypedRegisterSlot::F32(vec![2.0_f32; 3]),
            TypedRegisterSlot::Bytes(Vec::new()),
        ];
        b_clamp.attrs.output_shape = Some(make_shape(ElementType::F32, &[3]));
        assert!(!vm.try_step_typed_bundle(
            &b_clamp,
            ElementType::F32,
            &mut regs_clamp_mis,
            &mut pool
        ));

        // Typed `FlashAttentionFused`, `SlicedDiagonalDot`, `Constant`, `ReduceSumF32` guard branches
        let fa_attr = FlashAttentionFusionAttr {
            batch_size: 1,
            num_q_heads: 1,
            num_kv_heads: 1,
            gqa_ratio: GqaHeadRatio::new(1, 1)?,
            q_seq_len: 2,
            kv_seq_len: 2,
            head_dim: 2,
            scale_bits: 1.0_f32.to_bits(),
            mask_kind: AttentionMaskKind::Unmasked,
            quantize_probs_bf16: false,
        };
        let mut b_fa = make_bundle(TpuOpCode::FlashAttentionFused, &[0, 1, 2], 3);
        b_fa.attrs.output_shape = Some(make_shape(ElementType::Bf16, &[1, 1, 2, 2]));
        assert!(!vm.try_step_typed_bundle(
            &b_fa,
            ElementType::Bf16,
            &mut regs_clamp_mis,
            &mut pool
        ));
        b_fa.attrs.output_shape = Some(make_shape(ElementType::F32, &[1, 1, 2, 2]));
        b_fa.attrs.slice_limits = vec![1];
        assert!(!vm.try_step_typed_bundle(&b_fa, ElementType::F32, &mut regs_clamp_mis, &mut pool));
        b_fa.attrs.slice_limits.clear();
        b_fa.operand_slots = vec![0, 1];
        assert!(!vm.try_step_typed_bundle(&b_fa, ElementType::F32, &mut regs_clamp_mis, &mut pool));
        b_fa.operand_slots = vec![0, 1, 9];
        assert!(!vm.try_step_typed_bundle(&b_fa, ElementType::F32, &mut regs_clamp_mis, &mut pool));
        b_fa.operand_slots = vec![0, 1, 2];
        assert!(!vm.try_step_typed_bundle(&b_fa, ElementType::F32, &mut regs_clamp_mis, &mut pool));
        b_fa.attrs.flash_attention = Some(fa_attr);
        b_fa.attrs.input_shapes = vec![
            make_shape(ElementType::F32, &[1, 1, 2, 2]),
            make_shape(ElementType::F32, &[1, 1, 2, 2]),
            make_shape(ElementType::F32, &[1, 1, 2, 2]),
        ];
        let mut regs_fa_unaligned = vec![
            TypedRegisterSlot::Bytes(vec![0_u8; 1]),
            TypedRegisterSlot::F32(vec![1.0_f32; 4]),
            TypedRegisterSlot::F32(vec![1.0_f32; 4]),
            TypedRegisterSlot::Bytes(Vec::new()),
        ];
        assert!(vm.try_step_typed_bundle(
            &b_fa,
            ElementType::F32,
            &mut regs_fa_unaligned,
            &mut pool
        ));

        let mut b_sd = make_bundle(TpuOpCode::SlicedDiagonalDot, &[0, 1], 2);
        b_sd.attrs.output_shape = Some(make_shape(ElementType::Bf16, &[2]));
        assert!(!vm.try_step_typed_bundle(&b_sd, ElementType::Bf16, &mut regs_dot_r3, &mut pool));
        b_sd.attrs.output_shape = Some(make_shape(ElementType::F32, &[2]));
        b_sd.operand_slots = vec![0];
        assert!(!vm.try_step_typed_bundle(&b_sd, ElementType::F32, &mut regs_dot_r3, &mut pool));
        b_sd.operand_slots = vec![0, 9];
        assert!(!vm.try_step_typed_bundle(&b_sd, ElementType::F32, &mut regs_dot_r3, &mut pool));
        b_sd.operand_slots = vec![0, 1];
        assert!(!vm.try_step_typed_bundle(&b_sd, ElementType::F32, &mut regs_dot_r3, &mut pool));

        let b_empty_const = make_bundle(TpuOpCode::Constant, &[], 0);
        assert!(!vm.try_step_typed_bundle(
            &b_empty_const,
            ElementType::F32,
            &mut regs_dot_r3,
            &mut pool
        ));
        let b_empty_red = make_bundle(TpuOpCode::ReduceSumF32, &[0], 1);
        assert!(!vm.try_step_typed_bundle(
            &b_empty_red,
            ElementType::F32,
            &mut regs_dot_r3,
            &mut pool
        ));

        // `can_execute_program_with_borrowed_slices` extra_output_shapes & DotGeneralF32 with fused_dag
        let mut b_extra_out = make_bundle(TpuOpCode::Identity, &[0], 1);
        b_extra_out.attrs.extra_output_shapes = vec![make_shape(ElementType::F32, &[4])];
        let prog_extra_out = make_program(
            vec![b_extra_out],
            vec![1],
            vec![make_shape(ElementType::F32, &[4])],
        );
        assert!(!TpuCoreVmState::can_execute_program_with_borrowed_slices(
            &prog_extra_out
        ));

        let mut b_dot_fused = make_bundle(TpuOpCode::DotGeneralF32, &[0, 1], 2);
        b_dot_fused.attrs.output_shape = Some(make_shape(ElementType::F32, &[8, 8]));
        b_dot_fused.attrs.fused_dag = Some(FusedElementwiseDag {
            kind: FusionKind::LoopElementwise,
            region_id: FusionRegionId(0),
            num_local_regs: 1,
            output_reg: 0,
            output_elems: 64,
            external_strides: Vec::new(),
            ops: Vec::new(),
        });
        let prog_dot_fused = make_program(
            vec![b_dot_fused.clone()],
            vec![2],
            vec![make_shape(ElementType::F32, &[8, 8])],
        );
        assert!(!TpuCoreVmState::can_execute_program_with_borrowed_slices(
            &prog_dot_fused
        ));
        let mut b_dot_epilogue_empty = b_dot_fused.clone();
        b_dot_epilogue_empty.attrs.fused_dag = Some(FusedElementwiseDag {
            kind: FusionKind::OutputDotEpilogue,
            region_id: FusionRegionId(1),
            num_local_regs: 1,
            output_reg: 0,
            output_elems: 64,
            external_strides: Vec::new(),
            ops: Vec::new(),
        });
        assert!(!TpuCoreVmState::can_execute_program_with_borrowed_slices(
            &make_program(
                vec![b_dot_epilogue_empty],
                vec![2],
                vec![make_shape(ElementType::F32, &[8, 8])],
            )
        ));
        let mut b_dot_epilogue_bf16 = b_dot_fused;
        b_dot_epilogue_bf16.attrs.output_shape = Some(make_shape(ElementType::Bf16, &[8, 8]));
        assert!(!TpuCoreVmState::can_execute_program_with_borrowed_slices(
            &make_program(
                vec![b_dot_epilogue_bf16.clone()],
                vec![2],
                vec![make_shape(ElementType::Bf16, &[8, 8])],
            )
        ));
        let mut b_dot_epilogue_ok = b_dot_epilogue_bf16;
        b_dot_epilogue_ok.attrs.output_shape = Some(make_shape(ElementType::F32, &[8, 8]));
        b_dot_epilogue_ok.attrs.fused_dag = Some(FusedElementwiseDag {
            kind: FusionKind::OutputDotEpilogue,
            region_id: FusionRegionId(2),
            num_local_regs: 1,
            output_reg: 0,
            output_elems: 64,
            external_strides: Vec::new(),
            ops: vec![FusedMicroInstruction {
                opcode: TpuOpCode::NegF32,
                src0: FusedOperandSource::ExternalInput(0),
                src1: FusedOperandSource::InlineConstF32(0),
                src2: FusedOperandSource::InlineConstF32(0),
                dst_reg: 0,
                cmp_dir: 0,
            }],
        });
        assert!(TpuCoreVmState::can_execute_program_with_borrowed_slices(
            &make_program(
                vec![b_dot_epilogue_ok],
                vec![2],
                vec![make_shape(ElementType::F32, &[8, 8])],
            )
        ));

        // Exercise `as_le_bytes_slice`, `clone_pooled` `>= PARALLEL_MEMCPY_THRESHOLD_BYTES`,
        // `step_bundles_on_typed_registers_span`, and `is_typed_passthrough` branches.
        for slot in [
            TypedRegisterSlot::Bytes(vec![1_u8, 2_u8]),
            TypedRegisterSlot::F32(vec![1.0_f32]),
            TypedRegisterSlot::F64(vec![1.0_f64]),
            TypedRegisterSlot::I32(vec![7_i32]),
            TypedRegisterSlot::U32(vec![9_u32]),
            TypedRegisterSlot::I64(vec![11_i64]),
        ] {
            assert_ne!(slot.as_le_bytes_slice().len(), 0);
        }
        let large_bytes_slot =
            TypedRegisterSlot::Bytes(vec![0x5A_u8; PARALLEL_MEMCPY_THRESHOLD_BYTES]);
        let cloned_large = large_bytes_slot.clone_pooled(&mut pool);
        assert_eq!(
            cloned_large.as_le_bytes_slice().len(),
            PARALLEL_MEMCPY_THRESHOLD_BYTES
        );
        pool.recycle_slot(cloned_large);

        let mut b_sharding = make_bundle(TpuOpCode::CustomCall, &[0], 1);
        b_sharding.attrs.custom_call_target = String::from("Sharding");
        b_sharding.attrs.input_shapes = vec![make_shape(ElementType::F32, &[4])];
        b_sharding.attrs.output_shape = Some(make_shape(ElementType::F32, &[4]));
        let mut b_id_inplace = make_bundle(TpuOpCode::Identity, &[1], 1);
        b_id_inplace.attrs.input_shapes = vec![make_shape(ElementType::F32, &[4])];
        b_id_inplace.attrs.output_shape = Some(make_shape(ElementType::F32, &[4]));
        let mut b_id_clone = make_bundle(TpuOpCode::Identity, &[1], 2);
        b_id_clone.attrs.input_shapes = vec![make_shape(ElementType::F32, &[4])];
        b_id_clone.attrs.output_shape = Some(make_shape(ElementType::F32, &[4]));
        let mut b_id_mis = make_bundle(TpuOpCode::Reshape, &[1], 3);
        b_id_mis.attrs.input_shapes = vec![make_shape(ElementType::F32, &[4])];
        b_id_mis.attrs.output_shape = Some(make_shape(ElementType::F32, &[2]));
        let mut b_id_ty_mis = make_bundle(TpuOpCode::Reshape, &[1], 3);
        b_id_ty_mis.attrs.input_shapes = vec![make_shape(ElementType::F32, &[4])];
        b_id_ty_mis.attrs.output_shape = Some(make_shape(ElementType::S32, &[4]));
        let b_id_oob_src = make_bundle(TpuOpCode::Identity, &[99], 3);
        let b_id_oob_dst = make_bundle(TpuOpCode::Identity, &[1], 99);
        let span_bundles = vec![
            b_sharding,
            b_id_inplace,
            b_id_clone,
            b_id_mis,
            b_id_ty_mis,
            b_id_oob_src,
            b_id_oob_dst,
        ];
        let span_lu = TpuCoreVmState::compute_top_level_slot_last_uses(&span_bundles, &[2, 3], 4);
        let mut span_regs = vec![
            TypedRegisterSlot::F32(vec![3.0_f32; 4]),
            TypedRegisterSlot::default(),
            TypedRegisterSlot::default(),
            TypedRegisterSlot::default(),
        ];
        let mut span_last = Vec::new();
        vm.step_bundles_on_typed_registers_span(
            &span_bundles,
            0,
            ElementType::F32,
            &mut span_regs,
            &mut span_last,
            Some(&span_lu),
        );
        assert_eq!(
            span_regs.get(2).map(TypedRegisterSlot::as_f32_slice),
            Some([3.0_f32; 4].as_slice())
        );

        // Negative & partial `validate_program_embedding_bounds` branches
        let neg_b = (-1_i32).to_le_bytes();
        assert!(
            TpuCoreVmState::validate_program_embedding_bounds(
                &prog_sc,
                &[&tbl_b, &neg_b, &upd_b, &ok_b],
            )
            .is_err()
        );
        assert!(
            TpuCoreVmState::validate_program_embedding_bounds(
                &prog_sc,
                &[&tbl_b, &ok_b, &upd_b, &neg_b],
            )
            .is_err()
        );
        TpuCoreVmState::validate_program_embedding_bounds(&prog_sc, &[&tbl_b])?;

        let mut b_sc_no_ops = make_bundle(TpuOpCode::SparseCoreEmbeddingUpdateFused, &[], 0);
        b_sc_no_ops.attrs.sparsecore_embedding_update =
            Some(Box::new(SparseCoreEmbeddingUpdateAttr {
                table_rows: 4,
                feature_width: 2,
                scatter_overwrite: false,
                has_probe_gather: false,
                probe_col_start: 0,
                probe_col_limit: 2,
                probe_col_stride: 1,
            }));
        let mut b_sc_no_probe_slot =
            make_bundle(TpuOpCode::SparseCoreEmbeddingUpdateFused, &[0, 1, 2], 3);
        b_sc_no_probe_slot.attrs.sparsecore_embedding_update =
            Some(Box::new(SparseCoreEmbeddingUpdateAttr {
                table_rows: 4,
                feature_width: 2,
                scatter_overwrite: false,
                has_probe_gather: true,
                probe_col_start: 0,
                probe_col_limit: 2,
                probe_col_stride: 1,
            }));
        let prog_sc_variants = make_program(
            vec![b_sc_no_ops, b_sc_no_probe_slot],
            vec![3],
            vec![make_shape(ElementType::F32, &[1, 2])],
        );
        TpuCoreVmState::validate_program_embedding_bounds(
            &prog_sc_variants,
            &[&tbl_b, &ok_b, &upd_b],
        )?;

        // `execute_program_with_borrowed_slices` where `Reshape` consumes a `Cow::Owned` intermediate (`6111 F`)
        let f32_2_sh = make_shape(ElementType::F32, &[2]);
        let mut b_add_owned = make_bundle(TpuOpCode::AddF32, &[0, 1], 2);
        b_add_owned.attrs.input_shapes = vec![f32_2_sh.clone(), f32_2_sh.clone()];
        b_add_owned.attrs.output_shape = Some(f32_2_sh.clone());
        let mut b_reshape_owned = make_bundle(TpuOpCode::Reshape, &[2], 3);
        b_reshape_owned.attrs.input_shapes = vec![f32_2_sh];
        b_reshape_owned.attrs.output_shape = Some(make_shape(ElementType::F32, &[2, 1]));
        let prog_owned_reshape = make_program(
            vec![b_add_owned, b_reshape_owned],
            vec![3],
            vec![make_shape(ElementType::F32, &[2, 1])],
        );
        let in_f32_2 = [0_u8; 8];
        let borrowed_outs = vm.execute_compiled_program_borrowed_slices(
            &prog_owned_reshape,
            &[&in_f32_2, &in_f32_2],
            1,
        )?;
        assert_eq!(borrowed_outs.len(), 1);

        // Exercise `execute_compiled_program_borrowed_slices_with_donations` in-place donated mutation,
        // conflicting downstream consumer fallback, and OOB scatter error
        let tbl_sh = make_shape(ElementType::F32, &[4, 2]);
        let ids_sh = make_shape(ElementType::S32, &[1]);
        let upd_sh = make_shape(ElementType::F32, &[1, 2]);
        let mut b_don = make_bundle(TpuOpCode::SparseCoreEmbeddingUpdateFused, &[0, 1, 2], 3);
        b_don.attrs.input_shapes = vec![tbl_sh.clone(), ids_sh, upd_sh.clone()];
        b_don.attrs.output_shape = Some(tbl_sh.clone());
        b_don.attrs.sparsecore_embedding_update = Some(Box::new(SparseCoreEmbeddingUpdateAttr {
            table_rows: 4,
            feature_width: 2,
            scatter_overwrite: false,
            has_probe_gather: false,
            probe_col_start: 0,
            probe_col_limit: 2,
            probe_col_stride: 1,
        }));
        let prog_don = make_program(vec![b_don.clone()], vec![3], vec![tbl_sh.clone()]);
        let raw_tbl = [0_u8; 32];
        let raw_id = 1_i32.to_le_bytes();
        let raw_upd = [1.0_f32, 2.0_f32].map(f32::to_le_bytes).concat();
        let (don_outs, pending_muts) = vm.execute_compiled_program_borrowed_slices_with_donations(
            &prog_don,
            &[&raw_tbl, &raw_id, &raw_upd],
            1,
            &[Some(0), None, None],
        )?;
        assert_eq!(don_outs.first().map(Vec::len), Some(0));
        assert_eq!(pending_muts.len(), 1);

        // OOB scatter index on donated path returns EmbeddingScatterBoundsError
        let bad_id = 99_i32.to_le_bytes();
        assert!(
            vm.execute_compiled_program_borrowed_slices_with_donations(
                &prog_don,
                &[&raw_tbl, &bad_id, &raw_upd],
                1,
                &[Some(0), None, None],
            )
            .is_err()
        );

        // Downstream consumer of `table_slot` or duplicate output slot falls back safely to owned clone
        let mut b_after = make_bundle(TpuOpCode::Identity, &[0], 4);
        b_after.attrs.output_shape = Some(tbl_sh.clone());
        let prog_don_aliased = make_program(
            vec![b_don.clone(), b_after],
            vec![3, 4],
            vec![tbl_sh.clone(), tbl_sh.clone()],
        );
        let (_, no_pending_1) = vm.execute_compiled_program_borrowed_slices_with_donations(
            &prog_don_aliased,
            &[&raw_tbl, &raw_id, &raw_upd],
            2,
            &[Some(0), None, None],
        )?;
        assert!(no_pending_1.is_empty());

        let prog_don_dup_out = make_program(
            vec![b_don.clone()],
            vec![3, 0],
            vec![tbl_sh.clone(), tbl_sh.clone()],
        );
        let (_, no_pending_2) = vm.execute_compiled_program_borrowed_slices_with_donations(
            &prog_don_dup_out,
            &[&raw_tbl, &raw_id, &raw_upd],
            2,
            &[Some(0), None, None],
        )?;
        assert!(no_pending_2.is_empty());

        // Cover remaining donation guards: `has_probe_gather == true`, `o_idx >= output_count`,
        // `output_slots.get(o_idx) != Some(&bundle.output_slot)`, and trailing unrelated bundle
        let mut b_probed = b_don.clone();
        if let Some(sc) = b_probed.attrs.sparsecore_embedding_update.as_mut() {
            sc.has_probe_gather = true;
        }
        let prog_probed = make_program(vec![b_probed], vec![3], vec![tbl_sh.clone()]);
        let (_, no_pending_probed) = vm.execute_compiled_program_borrowed_slices_with_donations(
            &prog_probed,
            &[&raw_tbl, &raw_id, &raw_upd, &raw_id],
            1,
            &[Some(0), None, None, None],
        )?;
        assert!(no_pending_probed.is_empty());

        let (_, no_pending_oob_out) = vm.execute_compiled_program_borrowed_slices_with_donations(
            &prog_don,
            &[&raw_tbl, &raw_id, &raw_upd],
            1,
            &[Some(99), None, None],
        )?;
        assert!(no_pending_oob_out.is_empty());

        let mut b_unrelated = make_bundle(TpuOpCode::Identity, &[2], 4);
        b_unrelated.attrs.output_shape = Some(upd_sh.clone());
        let prog_with_unrelated = make_program(
            vec![b_don.clone(), b_unrelated],
            vec![3, 4],
            vec![tbl_sh.clone(), upd_sh],
        );
        let (_, pending_with_unrelated) = vm
            .execute_compiled_program_borrowed_slices_with_donations(
                &prog_with_unrelated,
                &[&raw_tbl, &raw_id, &raw_upd],
                2,
                &[Some(0), None, None],
            )?;
        assert_eq!(pending_with_unrelated.len(), 1);
        let (_, no_pending_wrong_slot) = vm
            .execute_compiled_program_borrowed_slices_with_donations(
                &prog_with_unrelated,
                &[&raw_tbl, &raw_id, &raw_upd],
                2,
                &[Some(1), None, None],
            )?;
        assert!(no_pending_wrong_slot.is_empty());

        let mut b_reads_out = make_bundle(TpuOpCode::Identity, &[3], 4);
        b_reads_out.attrs.output_shape = Some(tbl_sh.clone());
        let prog_reads_out = make_program(
            vec![b_don, b_reads_out],
            vec![3, 4],
            vec![tbl_sh.clone(), tbl_sh.clone()],
        );
        let (_, no_pending_reads_out) = vm
            .execute_compiled_program_borrowed_slices_with_donations(
                &prog_reads_out,
                &[&raw_tbl, &raw_id, &raw_upd],
                2,
                &[Some(0), None, None],
            )?;
        assert!(no_pending_reads_out.is_empty());

        // Cover `Slice` (`F32` vs `S4`) and `CustomCall` (`Sharding` vs other) zero-copy borrowing
        let mut b_sl_ok = make_bundle(TpuOpCode::Slice, &[0], 1);
        b_sl_ok.attrs.output_shape = Some(tbl_sh.clone());
        assert!(TpuCoreVmState::can_execute_program_with_borrowed_slices(
            &make_program(vec![b_sl_ok], vec![1], vec![tbl_sh])
        ));
        let mut b_sl_s4 = make_bundle(TpuOpCode::Slice, &[0], 1);
        let s4_sh = Shape {
            element_type: ElementType::S4,
            dims: vec![32],
            dynamic_dims: vec![false],
            layout: MemoryLayout::default_tpu_tiled(1),
        };
        b_sl_s4.attrs.output_shape = Some(s4_sh.clone());
        assert!(!TpuCoreVmState::can_execute_program_with_borrowed_slices(
            &make_program(vec![b_sl_s4], vec![1], vec![s4_sh])
        ));

        let sh_cc_32 = make_shape(ElementType::F32, &[32]);
        let raw_cc_32 = vec![0_u8; 128];
        let mut b_cc_sharding = make_bundle(TpuOpCode::CustomCall, &[0], 1);
        b_cc_sharding.attrs.custom_call_target = String::from("Sharding");
        b_cc_sharding.attrs.output_shape = Some(sh_cc_32.clone());
        let prog_cc_sharding = make_program(vec![b_cc_sharding], vec![1], vec![sh_cc_32.clone()]);
        assert!(TpuCoreVmState::can_execute_program_with_borrowed_slices(
            &prog_cc_sharding
        ));
        let cc_outs =
            vm.execute_compiled_program_borrowed_slices(&prog_cc_sharding, &[&raw_cc_32], 1)?;
        assert_eq!(
            cc_outs.first().map(Vec::as_slice),
            Some(raw_cc_32.as_slice())
        );

        let mut b_cc_other = make_bundle(TpuOpCode::CustomCall, &[0], 1);
        b_cc_other.attrs.custom_call_target = String::from("OtherCustom");
        b_cc_other.attrs.output_shape = Some(sh_cc_32.clone());
        assert!(!TpuCoreVmState::can_execute_program_with_borrowed_slices(
            &make_program(vec![b_cc_other], vec![1], vec![sh_cc_32])
        ));

        // Cover `compute_borrowed_exec_plan` scalar-splat `BroadcastInDim` elision + dead-register recycling
        let sh_1 = make_shape(ElementType::F32, &[1]);
        let sh_big = make_shape(ElementType::F32, &[262_144]);
        let mut b_bcast_ok = make_bundle(TpuOpCode::BroadcastInDim, &[1], 2);
        b_bcast_ok.attrs.input_shapes = vec![sh_1.clone()];
        b_bcast_ok.attrs.output_shape = Some(sh_big.clone());
        let mut b_bcast_dup = make_bundle(TpuOpCode::BroadcastInDim, &[1], 3);
        b_bcast_dup.attrs.input_shapes = vec![sh_1.clone()];
        b_bcast_dup.attrs.output_shape = Some(sh_big.clone());
        let mut b_add_big = make_bundle(TpuOpCode::AddF32, &[0, 2], 4);
        b_add_big.attrs.input_shapes = vec![sh_big.clone(), sh_big.clone()];
        b_add_big.attrs.output_shape = Some(sh_big.clone());
        let mut b_mul_big = make_bundle(TpuOpCode::MulF32, &[4, 2], 5);
        b_mul_big.attrs.input_shapes = vec![sh_big.clone(), sh_big.clone()];
        b_mul_big.attrs.output_shape = Some(sh_big.clone());
        // `b_bcast_dup` consumed against another splat `[2, 3]` -> `sibling_full == false` -> not elided!
        let mut b_bad_pair = make_bundle(TpuOpCode::AddF32, &[2, 3], 6);
        b_bad_pair.attrs.input_shapes = vec![sh_big.clone(), sh_big.clone()];
        b_bad_pair.attrs.output_shape = Some(sh_big.clone());
        // Unused splat (`has_consumer == false`) + splat feeding non-splat op (`Tanh` -> `op_ok == false`)
        let mut b_bcast_unused = make_bundle(TpuOpCode::BroadcastInDim, &[1], 7);
        b_bcast_unused.attrs.input_shapes = vec![sh_1.clone()];
        b_bcast_unused.attrs.output_shape = Some(sh_big.clone());
        let mut b_bcast_tanh = make_bundle(TpuOpCode::BroadcastInDim, &[1], 8);
        b_bcast_tanh.attrs.input_shapes = vec![sh_1.clone()];
        b_bcast_tanh.attrs.output_shape = Some(sh_big.clone());
        let mut b_tanh = make_bundle(TpuOpCode::TanhF32, &[8], 9);
        b_tanh.attrs.input_shapes = vec![sh_big.clone()];
        b_tanh.attrs.output_shape = Some(sh_big.clone());
        // Splat checks: non-empty broadcast_dims, output_slots member, non-1 input, small output, Bf16 output, 2-op bcast
        let mut b_bc_dims = b_bcast_ok.clone();
        b_bc_dims.output_slot = 10;
        b_bc_dims.attrs.broadcast_dims = vec![0];
        let mut b_bc_in2 = b_bcast_ok.clone();
        b_bc_in2.output_slot = 11;
        b_bc_in2.attrs.input_shapes = vec![make_shape(ElementType::F32, &[2])];
        let mut b_bc_small = b_bcast_ok.clone();
        b_bc_small.output_slot = 12;
        b_bc_small.attrs.output_shape = Some(make_shape(ElementType::F32, &[4]));
        let mut b_bc_bf16 = b_bcast_ok.clone();
        b_bc_bf16.output_slot = 13;
        b_bc_bf16.attrs.output_shape = Some(make_shape(ElementType::Bf16, &[262_144]));
        let mut b_bc_2op = make_bundle(TpuOpCode::BroadcastInDim, &[0, 1], 14);
        b_bc_2op.attrs.input_shapes = vec![sh_1];
        b_bc_2op.attrs.output_shape = Some(sh_big.clone());
        // Self-overwriting temporary register (`op_slot == bundle.output_slot`)
        let mut b_inplace_reg = make_bundle(TpuOpCode::Identity, &[5], 5);
        b_inplace_reg.attrs.input_shapes = vec![sh_big.clone()];
        b_inplace_reg.attrs.output_shape = Some(sh_big.clone());

        let prog_splat = make_program(
            vec![
                b_bcast_ok,
                b_bcast_dup,
                b_add_big,
                b_mul_big,
                b_bad_pair,
                b_bcast_unused,
                b_bcast_tanh,
                b_tanh,
                b_bc_dims,
                b_bc_in2,
                b_bc_small,
                b_bc_bf16,
                b_bc_2op,
                b_inplace_reg,
            ],
            vec![5],
            vec![sh_big],
        );
        let big_in = vec![0_u8; 262_144 * 4];
        let one_in = 2.0_f32.to_le_bytes();
        let splat_outs =
            vm.execute_compiled_program_borrowed_slices(&prog_splat, &[&big_in, &one_in], 1)?;
        assert_eq!(splat_outs.first().map(Vec::len), Some(262_144 * 4));

        // Cover zero-copy passthrough (`OutboundDma`, `WaitDma`, Shardy `CustomCall`), `Cow::Owned`
        // move vs. shared non-move (`can_move_owned == false`), and `sub_computations` predicates.
        let sh_f32_8 = make_shape(ElementType::F32, &[8]);
        let mut b_dma_out = make_bundle(TpuOpCode::OutboundDma, &[0], 1);
        b_dma_out.attrs.output_shape = Some(sh_f32_8.clone());
        let mut b_sdy_g2l = make_bundle(TpuOpCode::CustomCall, &[1], 2);
        b_sdy_g2l.attrs.custom_call_target = String::from("xla.sdy.GlobalToLocalShape");
        b_sdy_g2l.attrs.output_shape = Some(sh_f32_8.clone());
        let mut b_add_owned = make_bundle(TpuOpCode::AddF32, &[2, 0], 3);
        b_add_owned.attrs.input_shapes = vec![sh_f32_8.clone(), sh_f32_8.clone()];
        b_add_owned.attrs.output_shape = Some(sh_f32_8.clone());
        // `slot 3` (`Cow::Owned`) is still live after `b_wait_shared` because `b_add_tail` reads it!
        let mut b_wait_shared = make_bundle(TpuOpCode::WaitDma, &[3], 4);
        b_wait_shared.attrs.output_shape = Some(sh_f32_8.clone());
        let mut b_add_tail = make_bundle(TpuOpCode::AddF32, &[3, 4], 5);
        b_add_tail.attrs.input_shapes = vec![sh_f32_8.clone(), sh_f32_8.clone()];
        b_add_tail.attrs.output_shape = Some(sh_f32_8.clone());
        // `slot 5` (`Cow::Owned`) has its last use at `b_sdy_l2g`, so `can_move_owned == true`!
        let mut b_sdy_l2g = make_bundle(TpuOpCode::CustomCall, &[5], 6);
        b_sdy_l2g.attrs.custom_call_target = String::from("xla.sdy.LocalToGlobalShape");
        // Leave `output_shape = None` on `b_sdy_l2g` to cover `is_none_or` `None` branch, plus a
        // 2-operand `Identity` and size-mismatched `Reshape` to cover passthrough fallthroughs.
        let mut b_id_2op = make_bundle(TpuOpCode::Identity, &[6, 0], 7);
        b_id_2op.attrs.output_shape = Some(sh_f32_8.clone());
        let mut b_mismatch_sh = make_bundle(TpuOpCode::Reshape, &[7], 8);
        b_mismatch_sh.attrs.output_shape = Some(make_shape(ElementType::F32, &[4]));
        let prog_dma = make_program(
            vec![
                b_dma_out,
                b_sdy_g2l,
                b_add_owned,
                b_wait_shared,
                b_add_tail,
                b_sdy_l2g,
                b_id_2op,
                b_mismatch_sh,
            ],
            vec![7, 8],
            vec![sh_f32_8.clone(), make_shape(ElementType::F32, &[4])],
        );
        assert!(TpuCoreVmState::can_execute_program_with_borrowed_slices(
            &prog_dma
        ));
        let prog_fa_pref = make_program(
            vec![make_bundle(TpuOpCode::FlashAttentionFused, &[0], 1)],
            vec![1],
            vec![make_shape(ElementType::F32, &[4])],
        );
        assert!(TpuCoreVmState::prefers_borrowed_slice_execution(
            &prog_fa_pref,
            16
        ));
        let mut b_pad_big = make_bundle(TpuOpCode::Pad, &[0, 1], 2);
        b_pad_big.attrs.reduce_dims = vec![0];
        b_pad_big.attrs.output_shape = Some(make_shape(ElementType::F32, &[32]));
        let prog_pad_big = make_program(
            vec![b_pad_big],
            vec![2],
            vec![make_shape(ElementType::F32, &[32])],
        );
        assert!(!TpuCoreVmState::prefers_borrowed_slice_execution(
            &prog_pad_big,
            65_536
        ));
        let in_32 = [1.0_f32; 8].map(f32::to_le_bytes).concat();
        let dma_outs = vm.execute_compiled_program_borrowed_slices(&prog_dma, &[&in_32], 2)?;
        assert_eq!(dma_outs.first().map(Vec::len), Some(32));

        let mut b_red_sub = make_bundle(TpuOpCode::AllReduceSumF32, &[0], 1);
        b_red_sub.attrs.output_shape = Some(make_shape(ElementType::F32, &[4]));
        b_red_sub.attrs.sub_computations = vec![Vec::new()];
        let prog_red_sub = make_program(
            vec![b_red_sub.clone()],
            vec![1],
            vec![make_shape(ElementType::F32, &[4])],
        );
        assert!(TpuCoreVmState::can_execute_program_with_borrowed_slices(
            &prog_red_sub
        ));
        b_red_sub.opcode = TpuOpCode::AddF32;
        let prog_bad_sub = make_program(vec![b_red_sub], vec![1], vec![sh_f32_8]);
        assert!(!TpuCoreVmState::can_execute_program_with_borrowed_slices(
            &prog_bad_sub
        ));
        vm.step_v0_tile(
            &crate::compiler::VectorAluSlot::default(),
            Some(TpuOpCode::ReduceSumF32),
        );

        // Exercise `TypedRegisterSlot::first_i64_scalar` across all variants and byte integer widths
        assert_eq!(
            TypedRegisterSlot::I32(vec![-7]).first_i64_scalar(ElementType::S32),
            -7
        );
        assert_eq!(
            TypedRegisterSlot::I64(vec![42]).first_i64_scalar(ElementType::S64),
            42
        );
        assert_eq!(
            TypedRegisterSlot::U32(vec![99]).first_i64_scalar(ElementType::U32),
            99
        );
        assert_eq!(
            TypedRegisterSlot::F32(vec![3.0]).first_i64_scalar(ElementType::F32),
            3
        );
        assert_eq!(
            TypedRegisterSlot::F64(vec![5.0]).first_i64_scalar(ElementType::F64),
            5
        );
        assert_eq!(
            TypedRegisterSlot::Bytes(vec![1]).first_i64_scalar(ElementType::Pred),
            1
        );
        assert_eq!(
            TypedRegisterSlot::Bytes(vec![0xFE]).first_i64_scalar(ElementType::S8),
            -2
        );
        assert_eq!(
            TypedRegisterSlot::Bytes((-3_i16).to_le_bytes().to_vec())
                .first_i64_scalar(ElementType::S16),
            -3
        );
        assert_eq!(
            TypedRegisterSlot::Bytes(9_u16.to_le_bytes().to_vec())
                .first_i64_scalar(ElementType::U16),
            9
        );
        assert_eq!(
            TypedRegisterSlot::Bytes(11_u32.to_le_bytes().to_vec())
                .first_i64_scalar(ElementType::U32),
            11
        );
        assert_eq!(
            TypedRegisterSlot::Bytes((-13_i64).to_le_bytes().to_vec())
                .first_i64_scalar(ElementType::S64),
            -13
        );
        assert_eq!(
            TypedRegisterSlot::Bytes(17_i32.to_le_bytes().to_vec())
                .first_i64_scalar(ElementType::S32),
            17
        );

        // Exercise typed `Pow` and `Atan2` fast paths and ping-pong vs aliased `While` state moves
        let mut pool = ExecutionScratchPool::default();
        let sh_f32_2 = make_shape(ElementType::F32, &[2]);
        let mut typed_regs = vec![
            TypedRegisterSlot::F32(vec![2.0, 9.0]),
            TypedRegisterSlot::F32(vec![3.0, 0.5]),
            TypedRegisterSlot::default(),
            TypedRegisterSlot::default(),
            TypedRegisterSlot::default(),
        ];
        let mut pow_b = make_bundle(TpuOpCode::Pow, &[0, 1], 2);
        pow_b.attrs.input_shapes = vec![sh_f32_2.clone(), sh_f32_2.clone()];
        pow_b.attrs.output_shape = Some(sh_f32_2.clone());
        assert!(vm.try_step_typed_bundle(&pow_b, ElementType::F32, &mut typed_regs, &mut pool));
        assert_eq!(
            typed_regs.get(2).map(TypedRegisterSlot::as_f32_slice),
            Some(&[8.0_f32, 3.0_f32][..])
        );
        let mut atan2_b = make_bundle(TpuOpCode::Atan2, &[0, 1], 3);
        atan2_b.attrs.input_shapes = vec![sh_f32_2.clone(), sh_f32_2.clone()];
        atan2_b.attrs.output_shape = Some(sh_f32_2);
        assert!(vm.try_step_typed_bundle(&atan2_b, ElementType::F32, &mut typed_regs, &mut pool));

        // Aliased `while_body_slots` overlapping `while_state_slots` (`can_ping_pong_move == false`)
        let sh_i32_1 = make_shape(ElementType::S32, &[1]);
        let sh_pred_1 = make_shape(ElementType::Pred, &[1]);
        let mut cond_lt = make_bundle(TpuOpCode::CompareLt, &[1, 2], 3);
        cond_lt.attrs.input_shapes = vec![sh_i32_1.clone(), sh_i32_1.clone()];
        cond_lt.attrs.output_shape = Some(sh_pred_1);
        let mut body_inc = make_bundle(TpuOpCode::AddS32, &[1, 4], 1);
        body_inc.attrs.input_shapes = vec![sh_i32_1.clone(), sh_i32_1.clone()];
        body_inc.attrs.output_shape = Some(sh_i32_1);
        let mut aliased_while = make_bundle(TpuOpCode::While, &[0], 1);
        aliased_while.attrs.while_state_slots = vec![1];
        aliased_while.attrs.while_body_slots = vec![1];
        aliased_while.attrs.while_cond_slot = Some(3);
        aliased_while.attrs.sub_computations = vec![vec![cond_lt], vec![body_inc]];
        let mut w_regs = vec![
            TypedRegisterSlot::I32(vec![0]),
            TypedRegisterSlot::I32(vec![0]),
            TypedRegisterSlot::I32(vec![3]),
            TypedRegisterSlot::Bytes(vec![0]),
            TypedRegisterSlot::I32(vec![1]),
        ];
        let mut last_res = Vec::new();
        vm.step_while_bundle_typed(
            &aliased_while,
            ElementType::S32,
            &mut w_regs,
            &mut pool,
            &mut last_res,
        );
        assert_eq!(
            w_regs.get(1).map(TypedRegisterSlot::as_i32_slice),
            Some(&[3_i32][..])
        );
        Ok(())
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn test_probed_sparse_step_plan_and_bcast_passthrough_branches() -> LibTpuResult<()> {
        use crate::compiler::opcode::SparseCoreEmbeddingUpdateAttr;

        let mut vm = TpuCoreVmState::new();

        // 1. Size-preserving ascending `BroadcastInDim` zero-copy passthrough + rejection branches
        let sh_2x2 = make_shape(ElementType::F32, &[2, 2]);
        let sh_1x2x2 = make_shape(ElementType::F32, &[1, 2, 2]);
        let mut b_asc = make_bundle(TpuOpCode::BroadcastInDim, &[0], 1);
        b_asc.attrs.broadcast_dims = vec![1, 2];
        b_asc.attrs.input_shapes = vec![sh_2x2];
        b_asc.attrs.output_shape = Some(sh_1x2x2.clone());
        let mut b_desc = b_asc.clone();
        b_desc.attrs.broadcast_dims = vec![2, 1];
        b_desc.output_slot = 2;
        let mut b_et_mismatch = b_asc.clone();
        b_et_mismatch.attrs.output_shape = Some(make_shape(ElementType::S32, &[1, 2, 2]));
        b_et_mismatch.output_slot = 3;
        let raw_4f = [1.0_f32, 2.0, 3.0, 4.0]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect::<Vec<u8>>();
        let prog_bcast = make_program(vec![b_asc, b_desc, b_et_mismatch], vec![1], vec![sh_1x2x2]);
        let outs_bcast = vm.execute_compiled_program_borrowed_slices(&prog_bcast, &[&raw_4f], 1)?;
        assert_eq!(outs_bcast.first(), Some(&raw_4f));

        // 2. Full `ProbedSparseStepPlan` execution (`k_rows > 0`, `k_rows == 0`, bloom collision, OOB errors)
        let rows = 64_usize;
        let width = 4_usize;
        let n_ids = 32_usize;
        let tbl_sh = make_shape(ElementType::F32, &[64, 4]);
        let ids_sh = make_shape(ElementType::S32, &[32, 1]);
        let step_sh = make_shape(ElementType::F32, &[32, 4]);
        let probe_sh = make_shape(ElementType::S32, &[2]);
        let scalar_sh = make_shape(ElementType::F32, &[1]);
        let out_sh = make_shape(ElementType::F32, &[2, 4]);

        let mut g_b = make_bundle(TpuOpCode::Gather, &[1, 2], 6);
        g_b.attrs.input_shapes = vec![tbl_sh.clone(), ids_sh.clone()];
        g_b.attrs.output_shape = Some(step_sh.clone());
        g_b.attrs.collapsed_slice_dims = vec![0];
        g_b.attrs.gather_start_index_map = vec![0];
        g_b.attrs.gather_slice_sizes = vec![1, width];

        let dag = FusedElementwiseDag {
            kind: FusionKind::LoopElementwise,
            region_id: FusionRegionId(1),
            ops: vec![
                FusedMicroInstruction {
                    opcode: TpuOpCode::AddF32,
                    dst_reg: 0,
                    src0: FusedOperandSource::ExternalInput(0),
                    src1: FusedOperandSource::ExternalInput(1),
                    src2: FusedOperandSource::InlineConstF32(0),
                    cmp_dir: 0,
                },
                FusedMicroInstruction {
                    opcode: TpuOpCode::MulF32,
                    dst_reg: 0,
                    src0: FusedOperandSource::LocalReg(0),
                    src1: FusedOperandSource::ExternalInput(2),
                    src2: FusedOperandSource::InlineConstF32(0),
                    cmp_dir: 0,
                },
            ],
            num_local_regs: 1,
            output_reg: 0,
            output_elems: n_ids * width,
            external_strides: vec![
                FusedExternalInputStride::contiguous(n_ids * width),
                FusedExternalInputStride::contiguous(n_ids * width),
                FusedExternalInputStride {
                    repeat_inner: 1,
                    mod_len: 1,
                },
            ],
        };
        let mut step_b = make_bundle(TpuOpCode::FusedElementwise, &[6, 3, 5], 7);
        step_b.attrs.input_shapes = vec![step_sh.clone(), step_sh.clone(), scalar_sh];
        step_b.attrs.output_shape = Some(step_sh.clone());
        step_b.attrs.fused_dag = Some(dag);

        let sc_attr = SparseCoreEmbeddingUpdateAttr {
            table_rows: rows,
            feature_width: width,
            scatter_overwrite: false,
            has_probe_gather: true,
            probe_col_start: 0,
            probe_col_limit: width,
            probe_col_stride: 1,
        };
        let mut sc_b = make_bundle(TpuOpCode::SparseCoreEmbeddingUpdateFused, &[0, 2, 7, 4], 8);
        sc_b.attrs.input_shapes = vec![tbl_sh, ids_sh, step_sh, probe_sh];
        sc_b.attrs.output_shape = Some(out_sh.clone());
        sc_b.attrs.sparsecore_embedding_update = Some(Box::new(sc_attr.clone()));

        let prog_sc = make_program(
            vec![g_b.clone(), step_b.clone(), sc_b.clone()],
            vec![8],
            vec![out_sh],
        );
        let tbl_bytes: Vec<u8> = (0_u16..256_u16)
            .flat_map(|i| f32::from(i).to_le_bytes())
            .collect();
        let acc_bytes: Vec<u8> = (0_u16..256_u16)
            .flat_map(|i| (f32::from(i) * 0.5).to_le_bytes())
            .collect();
        let ids_match: Vec<u8> = (0..32_i32).flat_map(i32::to_le_bytes).collect();
        let grad_bytes: Vec<u8> = (0_u16..128_u16)
            .flat_map(|i| (f32::from(i) * 0.25).to_le_bytes())
            .collect();
        let probe_match: Vec<u8> = [3_i32, 17_i32]
            .into_iter()
            .flat_map(i32::to_le_bytes)
            .collect();
        let scale_bytes = 2.0_f32.to_le_bytes().to_vec();

        let outs_match = vm.execute_compiled_program_borrowed_slices(
            &prog_sc,
            &[
                &tbl_bytes,
                &acc_bytes,
                &ids_match,
                &grad_bytes,
                &probe_match,
                &scale_bytes,
            ],
            1,
        )?;
        assert_eq!(outs_match.first().map(Vec::len), Some(2 * width * 4));

        // Disjoint `probe_ids` (`k_rows == 0`, including bloom hash collision across `0..63`)
        let ids_low: Vec<u8> = (0..32_i32).flat_map(i32::to_le_bytes).collect();
        let probe_disjoint: Vec<u8> = [48_i32, 63_i32]
            .into_iter()
            .flat_map(i32::to_le_bytes)
            .collect();
        let outs_disjoint = vm.execute_compiled_program_borrowed_slices(
            &prog_sc,
            &[
                &tbl_bytes,
                &acc_bytes,
                &ids_low,
                &grad_bytes,
                &probe_disjoint,
                &scale_bytes,
            ],
            1,
        )?;
        assert_eq!(outs_disjoint.first().map(Vec::len), Some(2 * width * 4));

        // Out-of-bounds scatter ID (`99 >= 64`) must still fail upfront
        let mut ids_oob = ids_match.clone();
        ids_oob
            .get_mut(0..4)
            .into_iter()
            .for_each(|s| s.copy_from_slice(&99_i32.to_le_bytes()));
        assert!(
            vm.execute_compiled_program_borrowed_slices(
                &prog_sc,
                &[
                    &tbl_bytes,
                    &acc_bytes,
                    &ids_oob,
                    &grad_bytes,
                    &probe_match,
                    &scale_bytes
                ],
                1,
            )
            .is_err()
        );

        // 3. Exercise `compute_borrowed_exec_plan` rejection guards for `ProbedSparseStepPlan`
        let mut sc_no_attr = sc_b.clone();
        sc_no_attr.attrs.sparsecore_embedding_update = None;
        let mut sc_unprobed = sc_b.clone();
        sc_unprobed.attrs.sparsecore_embedding_update =
            Some(Box::new(SparseCoreEmbeddingUpdateAttr {
                has_probe_gather: false,
                ..sc_attr
            }));
        let mut sc_zero_w = sc_b.clone();
        sc_zero_w.attrs.sparsecore_embedding_update =
            Some(Box::new(SparseCoreEmbeddingUpdateAttr {
                feature_width: 0,
                ..sc_attr
            }));
        let mut sc_param_step = sc_b.clone();
        sc_param_step.operand_slots = vec![0, 2, 3, 4];
        let mut sc_short_ops = sc_b.clone();
        sc_short_ops.operand_slots = vec![0, 2];
        let mut step_non_fused = step_b.clone();
        step_non_fused.opcode = TpuOpCode::NegF32;
        step_non_fused.output_slot = 9;
        let mut sc_non_fused = sc_b.clone();
        sc_non_fused.operand_slots = vec![0, 2, 9, 4];
        let mut step_no_dag = step_b.clone();
        step_no_dag.attrs.fused_dag = None;
        step_no_dag.output_slot = 10;
        let mut sc_no_dag = sc_b.clone();
        sc_no_dag.operand_slots = vec![0, 2, 10, 4];
        let mut step_unaligned = step_b.clone();
        if let Some(ref mut d) = step_unaligned.attrs.fused_dag {
            d.output_elems = 129;
        }
        step_unaligned.output_slot = 11;
        let mut sc_unaligned = sc_b.clone();
        sc_unaligned.operand_slots = vec![0, 2, 11, 4];
        let mut step_small = step_b.clone();
        if let Some(ref mut d) = step_small.attrs.fused_dag {
            d.output_elems = 16;
        }
        step_small.output_slot = 12;
        let mut sc_small = sc_b.clone();
        sc_small.operand_slots = vec![0, 2, 12, 4];
        let mut g_bad_op = g_b;
        g_bad_op.attrs.gather_operand_batching_dims = vec![0];
        let guard_prog = make_program(
            vec![
                g_bad_op,
                step_b,
                sc_no_attr,
                sc_unprobed,
                sc_zero_w,
                sc_param_step,
                sc_short_ops,
                step_non_fused,
                sc_non_fused,
                step_no_dag,
                sc_no_dag,
                step_unaligned,
                sc_unaligned,
                step_small,
                sc_small,
                sc_b,
            ],
            vec![7, 8],
            vec![
                make_shape(ElementType::F32, &[32, 4]),
                make_shape(ElementType::F32, &[2, 4]),
            ],
        );
        let (_, _, def_m, plans) = TpuCoreVmState::compute_borrowed_exec_plan(&guard_prog, 6, 20);
        assert!(plans.is_empty());
        assert!(def_m.iter().all(|&b| !b));
        Ok(())
    }

    /// Exercises all remaining guard and fallback arms of `eval_probed_sparse_step_plan` and
    /// `compute_borrowed_exec_plan`.
    #[test]
    #[allow(clippy::too_many_lines, clippy::similar_names)]
    fn test_probed_sparse_step_plan_and_borrowed_exec_plan_exhaustive_guards() -> LibTpuResult<()> {
        use crate::compiler::opcode::SparseCoreEmbeddingUpdateAttr;

        let width = 4_usize;
        let n_ids = 32_usize;
        let sc_attr = SparseCoreEmbeddingUpdateAttr {
            table_rows: 64,
            feature_width: width,
            scatter_overwrite: false,
            has_probe_gather: true,
            probe_col_start: 0,
            probe_col_limit: width,
            probe_col_stride: 1,
        };

        // 1. Direct `eval_probed_sparse_step_plan` with `output_shape = None`, `fused_dag = None` (`6642 F`, `6649 F`)
        let mut bare_step = make_bundle(TpuOpCode::NegF32, &[0], 1);
        bare_step.attrs.output_shape = None;
        bare_step.attrs.fused_dag = None;
        let bare_prog = make_program(vec![bare_step], vec![1], Vec::new());
        let bare_plan = ProbedSparseStepPlan {
            sc_b_idx: 0,
            step_b_idx: 0,
            deferred_gathers: Vec::new(),
            width,
        };
        let ids_1 = 0_i32.to_le_bytes();
        let tbl_short: [u8; 0] = [];
        let reg_borrowed = vec![std::borrow::Cow::Borrowed(&tbl_short[..])];
        let direct_out = TpuCoreVmState::eval_probed_sparse_step_plan(
            &bare_prog,
            &bare_plan,
            &sc_attr,
            ElementType::S32,
            ElementType::S32,
            &[&tbl_short, &ids_1, &tbl_short, &ids_1],
            &reg_borrowed,
            CollectiveReductionOp::Sum,
        )?;
        assert_eq!(direct_out.len(), width * 4);

        // 2. End-to-end execution with `repeat_inner != 1` scalar stride (`6653 F`) and empty `acc`/`grad` slices (`6680 None`, `6703 None`)
        let mut g_base = make_bundle(TpuOpCode::Gather, &[1, 2], 6);
        g_base.attrs.input_shapes = vec![
            make_shape(ElementType::F32, &[64, 4]),
            make_shape(ElementType::S32, &[32, 1]),
        ];
        g_base.attrs.output_shape = Some(make_shape(ElementType::F32, &[32, 4]));
        g_base.attrs.collapsed_slice_dims = vec![0];
        g_base.attrs.gather_start_index_map = vec![0];
        g_base.attrs.gather_slice_sizes = vec![1, width];

        let base_dag = FusedElementwiseDag {
            kind: FusionKind::LoopElementwise,
            region_id: FusionRegionId(2),
            ops: vec![
                FusedMicroInstruction {
                    opcode: TpuOpCode::AddF32,
                    dst_reg: 0,
                    src0: FusedOperandSource::ExternalInput(0),
                    src1: FusedOperandSource::ExternalInput(1),
                    src2: FusedOperandSource::InlineConstF32(0),
                    cmp_dir: 0,
                },
                FusedMicroInstruction {
                    opcode: TpuOpCode::MulF32,
                    dst_reg: 0,
                    src0: FusedOperandSource::LocalReg(0),
                    src1: FusedOperandSource::ExternalInput(2),
                    src2: FusedOperandSource::InlineConstF32(0),
                    cmp_dir: 0,
                },
            ],
            num_local_regs: 1,
            output_reg: 0,
            output_elems: n_ids * width,
            external_strides: vec![
                FusedExternalInputStride::contiguous(n_ids * width),
                FusedExternalInputStride::contiguous(n_ids * width),
                FusedExternalInputStride {
                    repeat_inner: 2,
                    mod_len: 1,
                },
            ],
        };
        let mut step_base = make_bundle(TpuOpCode::FusedElementwise, &[6, 3, 5], 7);
        step_base.attrs.input_shapes = vec![
            make_shape(ElementType::F32, &[32, 4]),
            make_shape(ElementType::F32, &[32, 4]),
            make_shape(ElementType::F32, &[1]),
        ];
        step_base.attrs.output_shape = Some(make_shape(ElementType::F32, &[32, 4]));
        step_base.attrs.fused_dag = Some(base_dag.clone());

        let mut sc_base = make_bundle(TpuOpCode::SparseCoreEmbeddingUpdateFused, &[0, 2, 7, 4], 8);
        sc_base.attrs.input_shapes = vec![
            make_shape(ElementType::F32, &[64, 4]),
            make_shape(ElementType::S32, &[32, 1]),
            make_shape(ElementType::F32, &[32, 4]),
            make_shape(ElementType::S32, &[2]),
        ];
        sc_base.attrs.output_shape = Some(make_shape(ElementType::F32, &[2, 4]));
        sc_base.attrs.sparsecore_embedding_update = Some(Box::new(sc_attr));

        let short_prog = make_program(
            vec![g_base.clone(), step_base.clone(), sc_base.clone()],
            vec![8],
            vec![make_shape(ElementType::F32, &[2, 4])],
        );
        let ids_32: Vec<u8> = (0..32_i32).flat_map(i32::to_le_bytes).collect();
        let probes_2: Vec<u8> = [1_i32, 5_i32]
            .into_iter()
            .flat_map(i32::to_le_bytes)
            .collect();
        let scale_4b = 1.0_f32.to_le_bytes();
        let mut vm = TpuCoreVmState::new();
        let short_outs = vm.execute_compiled_program_borrowed_slices(
            &short_prog,
            &[&[], &[], &ids_32, &[], &probes_2, &scale_4b],
            1,
        )?;
        assert_eq!(short_outs.first().map(Vec::len), Some(2 * width * 4));

        // 3. `compute_borrowed_exec_plan` step-level rejections (`6850:45 T`, `6859 T`, `6863 F`, `6866 T`, `6871 T`, `6887 T`, `6888 F`, `6890 T`, `6891 F`)
        let mut sc_bf16_tbl = sc_base.clone();
        sc_bf16_tbl.attrs.input_shapes = vec![make_shape(ElementType::Bf16, &[64, 4])];

        let mut step_multi_use = step_base.clone();
        step_multi_use.output_slot = 10;
        let mut sc_multi_use = sc_base.clone();
        sc_multi_use.operand_slots = vec![0, 2, 10, 4];
        let extra_consumer = make_bundle(TpuOpCode::NegF32, &[10], 11);

        let mut sc_undef_step = sc_base.clone();
        sc_undef_step.operand_slots = vec![0, 2, 12, 4];

        let mut sc_before_step = sc_base.clone();
        sc_before_step.operand_slots = vec![0, 2, 13, 4];
        let mut step_after_sc = step_base.clone();
        step_after_sc.output_slot = 13;

        let mut step_bf16_out = step_base.clone();
        step_bf16_out.output_slot = 14;
        step_bf16_out.attrs.output_shape = Some(make_shape(ElementType::Bf16, &[32, 4]));
        let mut sc_bf16_out = sc_base.clone();
        sc_bf16_out.operand_slots = vec![0, 2, 14, 4];

        let mut step_bad_stride = step_base.clone();
        step_bad_stride.output_slot = 15;
        step_bad_stride.attrs.fused_dag = Some(FusedElementwiseDag {
            external_strides: vec![FusedExternalInputStride {
                repeat_inner: 1,
                mod_len: 64,
            }],
            ..base_dag.clone()
        });
        let mut sc_bad_stride = sc_base.clone();
        sc_bad_stride.operand_slots = vec![0, 2, 15, 4];

        let mut step_bad_rep_stride = step_base.clone();
        step_bad_rep_stride.output_slot = 17;
        step_bad_rep_stride.attrs.fused_dag = Some(FusedElementwiseDag {
            external_strides: vec![FusedExternalInputStride {
                repeat_inner: 2,
                mod_len: 64,
            }],
            ..base_dag.clone()
        });
        let mut sc_bad_rep_stride = sc_base.clone();
        sc_bad_rep_stride.operand_slots = vec![0, 2, 17, 4];

        let mut step_bad_in_et = step_base;
        step_bad_in_et.output_slot = 16;
        step_bad_in_et.attrs.input_shapes = vec![make_shape(ElementType::Bf16, &[32, 4])];
        let mut sc_bad_in_et = sc_base.clone();
        sc_bad_in_et.operand_slots = vec![0, 2, 16, 4];

        let rej_prog = make_program(
            vec![
                sc_bf16_tbl,
                step_multi_use,
                sc_multi_use,
                extra_consumer,
                sc_undef_step,
                sc_before_step,
                step_after_sc,
                step_bf16_out,
                sc_bf16_out,
                step_bad_stride,
                sc_bad_stride,
                step_bad_rep_stride,
                sc_bad_rep_stride,
                step_bad_in_et,
                sc_bad_in_et,
            ],
            vec![99],
            Vec::new(),
        );
        let (_, _, _, rej_plans) = TpuCoreVmState::compute_borrowed_exec_plan(&rej_prog, 6, 105);
        assert!(rej_plans.is_empty());

        // 4. `compute_borrowed_exec_plan` gather-level rejections inside a valid `step_b` (`6900..6931`)
        let mk_g = |out: usize, mutate: fn(&mut TpuInstructionBundle)| -> TpuInstructionBundle {
            let mut g = g_base.clone();
            g.output_slot = out;
            mutate(&mut g);
            g
        };
        let gather_candidates = vec![
            mk_g(10, |_| {}),
            mk_g(11, |_| {}),
            mk_g(14, |g| g.opcode = TpuOpCode::NegF32),
            mk_g(15, |g| g.operand_slots = vec![1]),
            mk_g(16, |g| g.attrs.gather_operand_batching_dims = vec![0]),
            mk_g(17, |g| g.attrs.gather_slice_sizes = vec![2, 4]),
            mk_g(18, |g| g.attrs.gather_slice_sizes = vec![1, 8]),
            mk_g(19, |g| g.attrs.input_shapes.clear()),
            mk_g(20, |g| {
                g.attrs.input_shapes = vec![
                    make_shape(ElementType::Bf16, &[64, 4]),
                    make_shape(ElementType::S32, &[32, 1]),
                ];
            }),
            mk_g(21, |g| {
                g.attrs.input_shapes = vec![
                    make_shape(ElementType::F32, &[64, 8]),
                    make_shape(ElementType::S32, &[32, 1]),
                ];
            }),
            mk_g(22, |g| {
                g.attrs.input_shapes = vec![
                    make_shape(ElementType::F32, &[64, 4]),
                    make_shape(ElementType::S64, &[32, 1]),
                ];
            }),
            mk_g(23, |g| {
                g.attrs.input_shapes = vec![
                    make_shape(ElementType::F32, &[64]),
                    make_shape(ElementType::S32, &[32, 1]),
                ];
            }),
        ];
        let op_slots: Vec<usize> = (10..=23).collect();
        let mut step_all = make_bundle(TpuOpCode::FusedElementwise, &op_slots, 30);
        step_all.attrs.input_shapes = vec![make_shape(ElementType::F32, &[32, 4]); op_slots.len()];
        step_all.attrs.output_shape = Some(make_shape(ElementType::F32, &[32, 4]));
        step_all.attrs.fused_dag = Some(FusedElementwiseDag {
            external_strides: vec![
                FusedExternalInputStride::contiguous(n_ids * width);
                op_slots.len()
            ],
            ..base_dag
        });
        let g_after_step = mk_g(13, |_| {});
        let extra_g_use = make_bundle(TpuOpCode::NegF32, &[11], 31);
        let mut sc_valid = sc_base;
        sc_valid.operand_slots = vec![0, 2, 30, 4];
        sc_valid.output_slot = 32;

        let mut g_bundles = gather_candidates;
        g_bundles.push(step_all);
        g_bundles.push(g_after_step);
        g_bundles.push(extra_g_use);
        g_bundles.push(sc_valid);
        let g_prog = make_program(g_bundles, vec![10, 31, 32], Vec::new());
        let (_, _, _, g_plans) = TpuCoreVmState::compute_borrowed_exec_plan(&g_prog, 6, 40);
        assert_eq!(g_plans.len(), 1);
        assert!(
            g_plans
                .first()
                .is_some_and(|p| p.deferred_gathers.is_empty())
        );
        Ok(())
    }

    /// Exercises non-`F32` fixed-width 2D `Transpose` (`[1, 0]`) execution in
    /// `try_step_typed_bundle` and `ironwood_mx_dot` rejection in
    /// `can_execute_program_with_borrowed_slices`.
    #[test]
    fn test_typed_bf16_transpose_2d_and_ironwood_mx_dot_borrowed_slice_rejection() {
        let mut vm = TpuCoreVmState::new();
        let mut pool = ExecutionScratchPool::default();
        let mut b_tr_bf16 = make_bundle(TpuOpCode::Transpose, &[0], 1);
        b_tr_bf16.attrs.input_shapes = vec![make_shape(ElementType::Bf16, &[2, 3])];
        b_tr_bf16.attrs.output_shape = Some(make_shape(ElementType::Bf16, &[3, 2]));
        b_tr_bf16.attrs.permutation = vec![1, 0];
        let mut regs_bf16 = vec![
            TypedRegisterSlot::Bytes(vec![1, 0, 2, 0, 3, 0, 4, 0, 5, 0, 6, 0]),
            TypedRegisterSlot::Bytes(Vec::new()),
        ];
        assert!(
            vm.try_step_typed_bundle(&b_tr_bf16, ElementType::Bf16, &mut regs_bf16, &mut pool,)
        );
        assert_eq!(
            regs_bf16.get(1).map(TypedRegisterSlot::as_bytes_slice),
            Some([1_u8, 0, 4, 0, 2, 0, 5, 0, 3, 0, 6, 0].as_slice())
        );
        let mut regs_bf16_short = vec![
            TypedRegisterSlot::Bytes(vec![1, 0, 2, 0]),
            TypedRegisterSlot::Bytes(Vec::new()),
        ];
        assert!(!vm.try_step_typed_bundle(
            &b_tr_bf16,
            ElementType::Bf16,
            &mut regs_bf16_short,
            &mut pool,
        ));
        let mut b_tr_c128 = b_tr_bf16;
        b_tr_c128.attrs.input_shapes = vec![make_shape(ElementType::C128, &[2, 3])];
        b_tr_c128.attrs.output_shape = Some(make_shape(ElementType::C128, &[3, 2]));
        assert!(!vm.try_step_typed_bundle(
            &b_tr_c128,
            ElementType::C128,
            &mut regs_bf16_short,
            &mut pool,
        ));

        let mut b_dot_mx = make_bundle(TpuOpCode::DotGeneralF32, &[0, 1], 2);
        b_dot_mx.attrs.input_shapes = vec![
            make_shape(ElementType::F8E4M3Fn, &[8, 32]),
            make_shape(ElementType::F8E4M3Fn, &[32, 8]),
        ];
        b_dot_mx.attrs.output_shape = Some(make_shape(ElementType::F32, &[8, 8]));
        b_dot_mx.attrs.ironwood_mx_dot =
            Some(crate::compiler::opcode::IronwoodMxBlockScaledDotAttrs {
                lhs_payload_dtype: ElementType::F8E4M3Fn,
                rhs_payload_dtype: ElementType::F8E4M3Fn,
                block_size: crate::types::MxScalingBlockSize::Block32OcpMxV1,
                rows_m: 8,
                inner_k: 32,
                cols_n: 8,
            });
        let prog_dot_mx = make_program(
            vec![b_dot_mx],
            vec![2],
            vec![make_shape(ElementType::F32, &[8, 8])],
        );
        assert!(!TpuCoreVmState::can_execute_program_with_borrowed_slices(
            &prog_dot_mx
        ));

        let mut sealed_prog_a = make_program(
            vec![make_bundle(TpuOpCode::Identity, &[0], 1)],
            vec![1],
            vec![make_shape(ElementType::F32, &[1])],
        );
        sealed_prog_a.sealed_resident_hash64 = 0x1003;
        let plan_miss = TpuCoreVmState::resolve_borrowed_exec_plan(&sealed_prog_a, 1, 4);
        let plan_hit = TpuCoreVmState::resolve_borrowed_exec_plan(&sealed_prog_a, 1, 4);
        assert!(std::rc::Rc::ptr_eq(&plan_miss, &plan_hit));
        let tl_miss = TpuCoreVmState::resolve_typed_liveness_plan(&sealed_prog_a, 1, 1);
        let tl_hit = TpuCoreVmState::resolve_typed_liveness_plan(&sealed_prog_a, 1, 1);
        assert!(std::rc::Rc::ptr_eq(&tl_miss, &tl_hit));
        let mut sealed_prog_b = sealed_prog_a;
        sealed_prog_b.sealed_resident_hash64 = 0x2003;
        let plan_collide = TpuCoreVmState::resolve_borrowed_exec_plan(&sealed_prog_b, 1, 4);
        assert!(!std::rc::Rc::ptr_eq(&plan_hit, &plan_collide));
        let tl_collide = TpuCoreVmState::resolve_typed_liveness_plan(&sealed_prog_b, 1, 1);
        assert!(!std::rc::Rc::ptr_eq(&tl_hit, &tl_collide));

        // Cover `try_contiguous_leading_slice` and `resolve_stationary_borrowed_slice` across all branches
        let raw_mat: Vec<u8> = (0_u16..32_768).flat_map(u16::to_le_bytes).collect();
        let mut hbm_sl = crate::hal::SparseHbmStore::new();
        hbm_sl.write_owned_bytes(0x7600_0000, raw_mat.clone());
        let reg_mat = hbm_sl
            .contiguous_slice(0x7600_0000, raw_mat.len())
            .unwrap_or(&[]);
        assert_eq!(reg_mat.len(), 65_536);

        let mut bad_attrs = InstructionAttrs::default();
        assert!(TpuCoreVmState::try_contiguous_leading_slice(reg_mat, &bad_attrs).is_none());
        bad_attrs.input_shapes = vec![make_shape(ElementType::Bf16, &[512, 64])];
        assert!(TpuCoreVmState::try_contiguous_leading_slice(reg_mat, &bad_attrs).is_none());
        bad_attrs.output_shape = Some(make_shape(ElementType::Bf16, &[]));
        bad_attrs.input_shapes = vec![make_shape(ElementType::Bf16, &[])];
        assert!(TpuCoreVmState::try_contiguous_leading_slice(reg_mat, &bad_attrs).is_none());
        bad_attrs.input_shapes = vec![make_shape(ElementType::Bf16, &[-1, 64])];
        bad_attrs.output_shape = Some(make_shape(ElementType::Bf16, &[2, 64]));
        assert!(TpuCoreVmState::try_contiguous_leading_slice(reg_mat, &bad_attrs).is_none());
        bad_attrs.input_shapes = vec![make_shape(ElementType::Bf16, &[512, 64])];
        assert!(TpuCoreVmState::try_contiguous_leading_slice(reg_mat, &bad_attrs).is_none());
        bad_attrs.slice_starts = vec![0, 0];
        assert!(TpuCoreVmState::try_contiguous_leading_slice(reg_mat, &bad_attrs).is_none());

        for (in_et, out_et, starts, limits, strides, src_len, expect_some) in [
            (
                ElementType::Bf16,
                ElementType::Bf16,
                vec![0_usize],
                vec![2_usize, 64],
                vec![1_usize, 1],
                65_536_usize,
                false,
            ),
            (
                ElementType::Bf16,
                ElementType::Bf16,
                vec![0, 0],
                vec![2],
                vec![1, 1],
                65_536,
                false,
            ),
            (
                ElementType::Bf16,
                ElementType::Bf16,
                vec![0, 0],
                vec![2, 64],
                vec![2, 1],
                65_536,
                false,
            ),
            (
                ElementType::Bf16,
                ElementType::F32,
                vec![0, 0],
                vec![2, 64],
                vec![1, 1],
                65_536,
                false,
            ),
            (
                ElementType::S4,
                ElementType::S4,
                vec![0, 0],
                vec![2, 64],
                vec![1, 1],
                65_536,
                false,
            ),
            (
                ElementType::Bf16,
                ElementType::Bf16,
                vec![4, 0],
                vec![2, 64],
                vec![1, 1],
                65_536,
                false,
            ),
            (
                ElementType::Bf16,
                ElementType::Bf16,
                vec![0, 0],
                vec![1024, 64],
                vec![1, 1],
                65_536,
                false,
            ),
            (
                ElementType::Bf16,
                ElementType::Bf16,
                vec![0, 1],
                vec![2, 64],
                vec![1, 1],
                65_536,
                false,
            ),
            (
                ElementType::Bf16,
                ElementType::Bf16,
                vec![0, 0],
                vec![2, 4],
                vec![1, 1],
                65_536,
                false,
            ),
            (
                ElementType::Bf16,
                ElementType::Bf16,
                vec![0, 0],
                vec![2, 64],
                vec![1, 1],
                16,
                false,
            ),
            (
                ElementType::Bf16,
                ElementType::Bf16,
                vec![1, 0],
                vec![3, 64],
                vec![1, 1],
                65_536,
                true,
            ),
        ] {
            let mut a = InstructionAttrs {
                input_shapes: vec![make_shape(in_et, &[512, 64])],
                output_shape: Some(make_shape(out_et, &[2, 64])),
                slice_starts: starts,
                slice_limits: limits,
                slice_strides: strides,
                ..InstructionAttrs::default()
            };
            let res = TpuCoreVmState::try_contiguous_leading_slice(
                reg_mat.get(..src_len).unwrap_or(&[]),
                &a,
            );
            assert_eq!(res.is_some(), expect_some);
            a.slice_strides.clear();
        }

        let mut b_row_sl = make_bundle(TpuOpCode::Slice, &[0], 2);
        b_row_sl.attrs.input_shapes = vec![make_shape(ElementType::Bf16, &[512, 64])];
        b_row_sl.attrs.output_shape = Some(make_shape(ElementType::Bf16, &[2, 64]));
        b_row_sl.attrs.slice_starts = vec![0, 0];
        b_row_sl.attrs.slice_limits = vec![2, 64];
        b_row_sl.attrs.slice_strides = vec![1, 1];

        let mut b_col_sl = make_bundle(TpuOpCode::Slice, &[1], 3);
        b_col_sl.attrs.input_shapes = vec![make_shape(ElementType::Bf16, &[512, 64])];
        b_col_sl.attrs.output_shape = Some(make_shape(ElementType::Bf16, &[512, 4]));
        b_col_sl.attrs.slice_starts = vec![0, 0];
        b_col_sl.attrs.slice_limits = vec![512, 4];
        b_col_sl.attrs.slice_strides = vec![1, 1];

        let mut b_owned_sl = b_col_sl.clone();
        b_owned_sl.operand_slots = vec![3];
        b_owned_sl.output_slot = 4;
        b_owned_sl.attrs.input_shapes = vec![make_shape(ElementType::Bf16, &[512, 4])];
        b_owned_sl.attrs.output_shape = Some(make_shape(ElementType::Bf16, &[512, 2]));
        b_owned_sl.attrs.slice_limits = vec![512, 2];

        let mut b_empty_sl = make_bundle(TpuOpCode::Slice, &[], 5);
        b_empty_sl.attrs.output_shape = Some(make_shape(ElementType::Bf16, &[1]));

        let mut sl_prog = make_program(
            vec![b_row_sl, b_col_sl.clone(), b_owned_sl, b_empty_sl],
            vec![2, 4],
            vec![
                make_shape(ElementType::Bf16, &[2, 64]),
                make_shape(ElementType::Bf16, &[512, 2]),
            ],
        );
        let mut vm_sl = TpuCoreVmState::new();
        // Unsealed (`sealed_resident_hash64 == 0`) + non-slab (`raw_mat.as_slice()`) fallback
        let unsealed_outs = vm_sl.execute_compiled_program_borrowed_slices(
            &sl_prog,
            &[reg_mat, raw_mat.as_slice()],
            2,
        );
        assert!(unsealed_outs.is_ok());
        // Sealed miss -> hit -> exact same-slot collision (`^ 0x10`) + oversized output
        sl_prog.sealed_resident_hash64 = 0x5501;
        let cold_sl =
            vm_sl.execute_compiled_program_borrowed_slices(&sl_prog, &[reg_mat, reg_mat], 2);
        let warm_sl =
            vm_sl.execute_compiled_program_borrowed_slices(&sl_prog, &[reg_mat, reg_mat], 2);
        assert_eq!(cold_sl, warm_sl);
        let real_tok = crate::hal::emulator::core_engine::lookup_immutable_hbm_slab_token(reg_mat)
            .unwrap_or(1);
        let rc_seed = TpuCoreVmState::resolve_stationary_borrowed_slice(
            0x5501,
            real_tok,
            1,
            &b_col_sl,
            ElementType::Bf16,
            reg_mat,
        );
        let rc_hit = TpuCoreVmState::resolve_stationary_borrowed_slice(
            0x5501,
            real_tok,
            1,
            &b_col_sl,
            ElementType::Bf16,
            reg_mat,
        );
        assert_eq!(rc_seed.as_slice(), rc_hit.as_slice());
        let rc_collide = TpuCoreVmState::resolve_stationary_borrowed_slice(
            0x5511,
            real_tok,
            1,
            &b_col_sl,
            ElementType::Bf16,
            reg_mat,
        );
        assert_eq!(rc_collide.as_slice().len(), 512 * 4 * 2);
        sl_prog.sealed_resident_hash64 = 0x7501;
        let non_tok_outs = vm_sl.execute_compiled_program_borrowed_slices(
            &sl_prog,
            &[reg_mat, raw_mat.as_slice()],
            2,
        );
        assert_eq!(non_tok_outs, warm_sl);

        let mut b_huge_sl = make_bundle(TpuOpCode::Slice, &[0], 1);
        b_huge_sl.attrs.input_shapes = vec![make_shape(ElementType::Bf16, &[512, 512])];
        b_huge_sl.attrs.output_shape = Some(make_shape(ElementType::Bf16, &[512, 300]));
        b_huge_sl.attrs.slice_starts = vec![0, 0];
        b_huge_sl.attrs.slice_limits = vec![512, 300];
        b_huge_sl.attrs.slice_strides = vec![1, 1];
        let mut huge_prog = make_program(
            vec![b_huge_sl],
            vec![1],
            vec![make_shape(ElementType::Bf16, &[512, 300])],
        );
        huge_prog.sealed_resident_hash64 = 0x8501;
        let huge_vec = vec![0_u8; 512 * 512 * 2];
        hbm_sl.write_owned_bytes(0x7700_0000, huge_vec);
        let huge_reg = hbm_sl
            .contiguous_slice(0x7700_0000, 512 * 512 * 2)
            .unwrap_or(&[]);
        assert!(
            vm_sl
                .execute_compiled_program_borrowed_slices(&huge_prog, &[huge_reg], 1)
                .is_ok()
        );
    }
}
