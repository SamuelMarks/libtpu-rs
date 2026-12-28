//! Architectural `TensorCore` VLIW execution state machine ([`TpuCoreVmState`] / [`DeepSeaVm`]).
#![allow(unused_imports)]

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

use super::{FusedExtInputView, SimulatedTpuHal, StridedReductionPlan};
use crate::compiler::{CompiledProgram, TpuInstructionBundle};
use crate::error::{LibTpuError, LibTpuResult};
use crate::types::{CollectiveReductionOp, ElementType};
use std::cell::RefCell;
use std::collections::BTreeMap;

/// Maximum number of recycled typed vectors retained per lane type in [`ExecutionScratchPool`].
pub(super) const MAX_SCRATCH_POOL_VECS: usize = 32;

/// Process-wide monotonic counter tracking host-CPU [`TpuCoreVmState`] and
/// [`ArchitecturalBitStreamEngine`] bundle evaluations (`GLOBAL_HOST_VM_BUNDLE_EXECUTIONS`).
static GLOBAL_HOST_VM_BUNDLE_EXECUTIONS: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);

/// Increments `GLOBAL_HOST_VM_BUNDLE_EXECUTIONS` by `bundles` (`>= 1`).
///
/// # Arguments
///
/// * `bundles` - Number of host-CPU VM instruction bundles evaluated in this step.
#[inline]
pub fn record_host_vm_bundle_executions(bundles: u64) {
    GLOBAL_HOST_VM_BUNDLE_EXECUTIONS
        .fetch_add(bundles.max(1), std::sync::atomic::Ordering::Relaxed);
}

/// Returns the cumulative process-wide [`crate::types::HostVmExecutionCount`] of host-CPU
/// [`TpuCoreVmState`] / [`ArchitecturalBitStreamEngine`] bundle evaluations.
#[must_use]
#[inline]
pub fn global_host_vm_bundle_executions() -> crate::types::HostVmExecutionCount {
    crate::types::HostVmExecutionCount(
        GLOBAL_HOST_VM_BUNDLE_EXECUTIONS.load(std::sync::atomic::Ordering::Relaxed),
    )
}

/// Maximum capacity in bytes (`16 MiB`) for a vector retained in [`ExecutionScratchPool`].
pub(super) const MAX_SCRATCH_RETAIN_BYTES: usize = 16 * 1024 * 1024;

/// Strongly-typed VM register slot (`TypedRegisterSlot`) holding native typed lane vectors across producer-consumer instruction chains without intermediate `u8 <-> f64`
///
/// round-trips.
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
pub(super) const fn f32_to_bf16_bits_rne(val: f32) -> u16 {
    if val.is_nan() {
        0x7FC0_u16
    } else {
        let bits = val.to_bits();
        let rounded = bits.wrapping_add(0x7FFF + ((bits >> 16) & 1));
        (rounded >> 16) as u16
    }
}

/// RAII byte buffer holding a memoized stationary `Slice` output registered via [`super::emulator::core_engine::refresh_slab_token`] so downstream contractions hit
///
/// `PackedPanelCache` / `TLS_PACKED_PANEL_L1` without re-slicing or re-packing.
#[derive(Debug)]
pub(super) struct RegisteredStationarySlice(Vec<u8>);

impl RegisteredStationarySlice {
    /// Registers `bytes` in the immutable HBM slab token table and returns a managed wrapper.
    ///
    /// # Arguments
    ///
    /// * `bytes` - Evaluated stationary `Slice` byte buffer.
    pub(super) fn new(bytes: Vec<u8>) -> Self {
        emulator::core_engine::refresh_slab_token(&bytes);
        Self(bytes)
    }

    /// Borrows the underlying byte slice.
    #[inline]
    pub(super) fn as_slice(&self) -> &[u8] {
        self.0.as_slice()
    }
}

impl Drop for RegisteredStationarySlice {
    fn drop(&mut self) {
        emulator::core_engine::remove_slab_token(&self.0);
    }
}

/// Thread-local memoized stationary `Slice` cache entry `((program_hash64, src_slab_tok, bundle_idx), slice_rc)`.
pub(super) type StationarySliceCacheSlot =
    Option<((u64, u64, usize), std::rc::Rc<RegisteredStationarySlice>)>;

/// Maximum output byte size (`256 KiB`) eligible for stationary `Slice` memoization.
pub(super) const MAX_MEMOIZED_STATIONARY_SLICE_BYTES: usize = 262_144;

/// Thread-local reusable vector arena (`ExecutionScratchPool`) eliminating per-instruction heap
/// allocations across [`TpuCoreVmState::execute_compiled_program`].
#[derive(Debug, Default)]
pub struct ExecutionScratchPool {
    /// Recycled `Vec<u8>` buffers.
    pub(super) bytes: Vec<Vec<u8>>,
    /// Recycled `Vec<f32>` buffers.
    pub(super) f32s: Vec<Vec<f32>>,
    /// Recycled `Vec<f64>` buffers.
    pub(super) f64s: Vec<Vec<f64>>,
    /// Recycled `Vec<i32>` buffers.
    pub(super) i32s: Vec<Vec<i32>>,
    /// Recycled `Vec<u32>` buffers.
    pub(super) u32s: Vec<Vec<u32>>,
    /// Recycled `Vec<i64>` buffers.
    pub(super) i64s: Vec<Vec<i64>>,
    /// Persistent L1 strip-mining local register buffer for [`crate::compiler::FusedElementwiseDag`].
    pub(super) strip_scratch: Vec<f32>,
}

thread_local! {
    /// Per-thread [`ExecutionScratchPool`] reused across VM program executions.
    pub(super) static THREAD_EXECUTION_SCRATCH_POOL: RefCell<ExecutionScratchPool> =
        const { RefCell::new(ExecutionScratchPool::new()) };
    /// Per-thread monotonic acquisition counter (`!Drop` native TLS fast-path).
    pub(super) static THREAD_SCRATCH_POOL_ACQUISITIONS: std::cell::Cell<u64> =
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
            recycle_large_hbm_slab(v);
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
                // SAFETY: `len <= v.capacity()` and `write_bytes` lowers directly to `@llvm.memset`.
                unsafe {
                    std::ptr::write_bytes(v.as_mut_ptr(), 0, len);
                    v.set_len(len);
                }
                return v;
            }
            self.recycle_bytes(v);
        }
        vec![0_u8; len]
    }

    /// Takes a zero-initialized `Vec<f32>` of exact length `len`,
    ///
    /// reusing hot pooled capacity when available or allocating OS lazy zero-pages (`vec![0.0_f32; len]`) for large tensors.
    ///
    /// # Arguments
    ///
    /// * `len` - Exact `f32` element length required.
    #[must_use]
    pub fn take_zeroed_f32(&mut self, len: usize) -> Vec<f32> {
        if let Some(mut v) = self.f32s.pop() {
            if v.capacity() >= len {
                // SAFETY: `len <= v.capacity()` and IEEE-754 all-zero bits is `+0.0_f32`.
                unsafe {
                    std::ptr::write_bytes(v.as_mut_ptr(), 0, len);
                    v.set_len(len);
                }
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
                // SAFETY: `len <= v.capacity()` and all-zero bits is `0_i32`.
                unsafe {
                    std::ptr::write_bytes(v.as_mut_ptr(), 0, len);
                    v.set_len(len);
                }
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
                // SAFETY: `len <= v.capacity()` and all-zero bits is `0_u32`.
                unsafe {
                    std::ptr::write_bytes(v.as_mut_ptr(), 0, len);
                    v.set_len(len);
                }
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

/// Static empty [`TypedRegisterSlot`] fallback returned by [`reg_ref`] for out-of-bounds indices.
static EMPTY_TYPED_REGISTER_SLOT: TypedRegisterSlot = TypedRegisterSlot::Bytes(Vec::new());

/// Static zeroed 128-lane vector row fallback returned by [`grid_get_word`].
static ZERO_VREG_SUBLANE_ROW: [u32; 128] = [0_u32; 128];

/// Static default [`TpuInstructionBundle`] fallback returned by [`bundle_at`].
static EMPTY_INSTRUCTION_BUNDLE: std::sync::LazyLock<TpuInstructionBundle> =
    std::sync::LazyLock::new(|| TpuInstructionBundle {
        pc_offset: 0,
        opcode: crate::compiler::TpuOpCode::Identity,
        operand_slots: Vec::new(),
        output_slot: 0,
        sync_flag_id: 0,
        attrs: crate::compiler::InstructionAttrs::default(),
    });

/// Static default [`crate::types::Shape`] fallback returned by [`shape_at`].
static EMPTY_TENSOR_SHAPE: std::sync::LazyLock<crate::types::Shape> =
    std::sync::LazyLock::new(|| crate::types::Shape {
        element_type: ElementType::F32,
        dims: Vec::new(),
        dynamic_dims: Vec::new(),
        layout: crate::types::MemoryLayout::default_tpu_tiled(0),
    });

/// Reads a `Copy` element from `slice` at `idx`, returning `default` when out of bounds.
///
/// # Arguments
///
/// * `slice` - Source slice to read.
/// * `idx` - Zero-based element index.
/// * `default` - Fallback value when `idx >= slice.len()`.
#[inline]
pub(super) fn val_at<T: Copy>(slice: &[T], idx: usize, default: T) -> T {
    slice.get(idx).copied().unwrap_or(default)
}

/// Writes `val` into `slice` at `idx` when in bounds without panicking.
///
/// # Arguments
///
/// * `slice` - Mutable target slice.
/// * `idx` - Zero-based element index.
/// * `val` - Value to store.
#[inline]
pub(super) fn set_val_at<T: Default>(slice: &mut [T], idx: usize, val: T) {
    let mut scratch = T::default();
    *slice.get_mut(idx).unwrap_or(&mut scratch) = val;
}

/// Borrows `typed_regs[idx]` or [`EMPTY_TYPED_REGISTER_SLOT`] when out of bounds.
///
/// # Arguments
///
/// * `typed_regs` - VM typed register slice.
/// * `idx` - Zero-based register slot index.
#[inline]
pub(super) fn reg_ref(typed_regs: &[TypedRegisterSlot], idx: usize) -> &TypedRegisterSlot {
    typed_regs.get(idx).unwrap_or(&EMPTY_TYPED_REGISTER_SLOT)
}

/// Takes `typed_regs[idx]` via [`std::mem::take`], returning `Default` when out of bounds.
///
/// # Arguments
///
/// * `typed_regs` - Mutable VM typed register slice.
/// * `idx` - Zero-based register slot index.
#[inline]
pub(super) fn reg_take(typed_regs: &mut [TypedRegisterSlot], idx: usize) -> TypedRegisterSlot {
    let mut scratch = TypedRegisterSlot::default();
    std::mem::take(typed_regs.get_mut(idx).unwrap_or(&mut scratch))
}

/// Converts `typed_regs[idx]` in place to [`TypedRegisterSlot::Bytes`] using `pool`.
///
/// # Arguments
///
/// * `typed_regs` - Mutable VM typed register slice.
/// * `idx` - Zero-based register slot index.
/// * `pool` - Thread-local [`ExecutionScratchPool`].
#[inline]
pub(super) fn reg_ensure_bytes(
    typed_regs: &mut [TypedRegisterSlot],
    idx: usize,
    pool: &mut ExecutionScratchPool,
) {
    let mut scratch = TypedRegisterSlot::default();
    typed_regs
        .get_mut(idx)
        .unwrap_or(&mut scratch)
        .ensure_bytes_in_place(pool);
}

/// Promotes `typed_regs[idx]` in place to [`TypedRegisterSlot::F32`] using `pool`.
///
/// # Arguments
///
/// * `typed_regs` - Mutable VM typed register slice.
/// * `idx` - Zero-based register slot index.
/// * `pool` - Thread-local [`ExecutionScratchPool`].
#[inline]
pub(super) fn reg_promote_f32(
    typed_regs: &mut [TypedRegisterSlot],
    idx: usize,
    pool: &mut ExecutionScratchPool,
) -> bool {
    let mut scratch = TypedRegisterSlot::default();
    typed_regs
        .get_mut(idx)
        .unwrap_or(&mut scratch)
        .promote_to_f32_in_place(pool)
}

/// Promotes `typed_regs[idx]` in place to [`TypedRegisterSlot::F64`] using `pool`.
///
/// # Arguments
///
/// * `typed_regs` - Mutable VM typed register slice.
/// * `idx` - Zero-based register slot index.
/// * `pool` - Thread-local [`ExecutionScratchPool`].
#[inline]
pub(super) fn reg_promote_f64(
    typed_regs: &mut [TypedRegisterSlot],
    idx: usize,
    pool: &mut ExecutionScratchPool,
) -> bool {
    let mut scratch = TypedRegisterSlot::default();
    typed_regs
        .get_mut(idx)
        .unwrap_or(&mut scratch)
        .promote_to_f64_in_place(pool)
}

/// Promotes `typed_regs[idx]` in place to [`TypedRegisterSlot::I32`] using `pool`.
///
/// # Arguments
///
/// * `typed_regs` - Mutable VM typed register slice.
/// * `idx` - Zero-based register slot index.
/// * `pool` - Thread-local [`ExecutionScratchPool`].
#[inline]
pub(super) fn reg_promote_i32(
    typed_regs: &mut [TypedRegisterSlot],
    idx: usize,
    pool: &mut ExecutionScratchPool,
) -> bool {
    let mut scratch = TypedRegisterSlot::default();
    typed_regs
        .get_mut(idx)
        .unwrap_or(&mut scratch)
        .promote_to_i32_in_place(pool)
}

/// Promotes `typed_regs[idx]` in place to [`TypedRegisterSlot::U32`] using `pool`.
///
/// # Arguments
///
/// * `typed_regs` - Mutable VM typed register slice.
/// * `idx` - Zero-based register slot index.
/// * `pool` - Thread-local [`ExecutionScratchPool`].
#[inline]
pub(super) fn reg_promote_u32(
    typed_regs: &mut [TypedRegisterSlot],
    idx: usize,
    pool: &mut ExecutionScratchPool,
) -> bool {
    let mut scratch = TypedRegisterSlot::default();
    typed_regs
        .get_mut(idx)
        .unwrap_or(&mut scratch)
        .promote_to_u32_in_place(pool)
}

/// Promotes `typed_regs[idx]` in place to [`TypedRegisterSlot::I64`] using `pool`.
///
/// # Arguments
///
/// * `typed_regs` - Mutable VM typed register slice.
/// * `idx` - Zero-based register slot index.
/// * `pool` - Thread-local [`ExecutionScratchPool`].
#[inline]
pub(super) fn reg_promote_i64(
    typed_regs: &mut [TypedRegisterSlot],
    idx: usize,
    pool: &mut ExecutionScratchPool,
) -> bool {
    let mut scratch = TypedRegisterSlot::default();
    typed_regs
        .get_mut(idx)
        .unwrap_or(&mut scratch)
        .promote_to_i64_in_place(pool)
}

/// Reads `(sublane, lane)` from an `[8, 128]` vector register grid without panicking.
///
/// # Arguments
///
/// * `grid` - 2D `[8, 128]` `u32` register tile.
/// * `sublane` - Sublane index (`0..8`).
/// * `lane` - Lane index (`0..128`).
#[inline]
pub(super) fn grid_get_word(grid: &[[u32; 128]; 8], sublane: usize, lane: usize) -> u32 {
    val_at(grid.get(sublane).unwrap_or(&ZERO_VREG_SUBLANE_ROW), lane, 0)
}

/// Writes `word` into `(sublane, lane)` of an `[8, 128]` vector register grid without panicking.
///
/// # Arguments
///
/// * `grid` - Mutable 2D `[8, 128]` `u32` register tile.
/// * `sublane` - Sublane index (`0..8`).
/// * `lane` - Lane index (`0..128`).
/// * `word` - 32-bit word to write.
#[inline]
pub(super) fn grid_set_word(grid: &mut [[u32; 128]; 8], sublane: usize, lane: usize, word: u32) {
    let mut scratch_row = [0_u32; 128];
    let mut scratch_word = 0_u32;
    *grid
        .get_mut(sublane)
        .unwrap_or(&mut scratch_row)
        .get_mut(lane)
        .unwrap_or(&mut scratch_word) = word;
}

/// Reads a 128-lane sublane row from `grid` at `sublane`.
///
/// # Arguments
///
/// * `grid` - 2D `[8, 128]` `u32` register tile.
/// * `sublane` - Sublane index (`0..8`).
#[inline]
pub(super) fn grid_get_row(grid: &[[u32; 128]; 8], sublane: usize) -> [u32; 128] {
    val_at(grid, sublane, [0_u32; 128])
}

/// Writes a 128-lane sublane row into `grid` at `sublane`.
///
/// # Arguments
///
/// * `grid` - Mutable 2D `[8, 128]` `u32` register tile.
/// * `sublane` - Sublane index (`0..8`).
/// * `row` - 128-word row to write.
#[inline]
#[allow(clippy::large_types_passed_by_value)]
pub(super) fn grid_set_row(grid: &mut [[u32; 128]; 8], sublane: usize, row: [u32; 128]) {
    let mut scratch_row = [0_u32; 128];
    *grid.get_mut(sublane).unwrap_or(&mut scratch_row) = row;
}

/// Borrows `bundles[idx]` or [`EMPTY_INSTRUCTION_BUNDLE`] when out of bounds.
///
/// # Arguments
///
/// * `bundles` - Program instruction bundle slice.
/// * `idx` - Zero-based bundle index.
#[inline]
pub(super) fn bundle_at(bundles: &[TpuInstructionBundle], idx: usize) -> &TpuInstructionBundle {
    bundles.get(idx).unwrap_or(&EMPTY_INSTRUCTION_BUNDLE)
}

/// Borrows `shapes[idx]` or [`EMPTY_TENSOR_SHAPE`] when out of bounds.
///
/// # Arguments
///
/// * `shapes` - Tensor shape slice.
/// * `idx` - Zero-based shape index.
#[inline]
pub(super) fn shape_at(shapes: &[crate::types::Shape], idx: usize) -> &crate::types::Shape {
    shapes.get(idx).unwrap_or(&EMPTY_TENSOR_SHAPE)
}

/// Borrows `reg_borrowed[idx]` as a byte slice or `&[]` when out of bounds.
///
/// # Arguments
///
/// * `reg_borrowed` - Borrowed/owned `Cow` register table.
/// * `idx` - Zero-based register slot index.
#[inline]
pub(super) fn borrowed_reg_bytes<'a>(
    reg_borrowed: &'a [std::borrow::Cow<'a, [u8]>],
    idx: usize,
) -> &'a [u8] {
    reg_borrowed.get(idx).map_or(&[], AsRef::as_ref)
}

/// Parallel byte copy helpers, `xla_tpu_rem_f32`, and `TypedRegisterSlot` promotion methods.
///
mod typed_registers;
#[allow(clippy::wildcard_imports, unused_imports, clippy::redundant_pub_crate)]
pub(crate) use self::typed_registers::*;
/// 2D `[8, 128]` vector register tiles, `TpuCoreVmState` definition, and VLIW bundle stepper.
///
mod vreg_tile_2d;
pub use self::vreg_tile_2d::*;
/// `IMEM` binary bitstream execution, `DeepSea` proto runner, and `CoreDump` synthesis.
///
mod imem_bundle_decoder;
#[allow(clippy::wildcard_imports, unused_imports)]
use self::imem_bundle_decoder::*;
/// Typed register execution for fused `ThreeFry` PRNG, casts, `Iota`, `Pad`, `Transpose`, and `Slice`.
///
mod typed_convert_shape_exec;
#[allow(clippy::wildcard_imports, unused_imports)]
use self::typed_convert_shape_exec::*;
/// Typed register execution for unary math, integer/float binary ALU, fused DAGs, and linear algebra.
///
mod typed_unary_binary_exec;
#[allow(clippy::wildcard_imports, unused_imports)]
use self::typed_unary_binary_exec::*;
/// Typed register execution for `DotGeneral` contractions and ternary `Select` / `Clamp` bundles.
///
mod typed_dot_ternary_exec;
#[allow(clippy::wildcard_imports, unused_imports)]
use self::typed_dot_ternary_exec::*;
/// Typed register dispatcher for `FlashAttention`, reductions, control flow, and liveness recycling.
///
mod typed_bundle_step_exec;
#[allow(clippy::wildcard_imports, unused_imports)]
use self::typed_bundle_step_exec::*;
/// Top-level `CompiledProgram` typed-slot and zero-copy borrowed-slice HBM execution engines.
///
mod compiled_program_exec;
#[allow(clippy::wildcard_imports, unused_imports)]
use self::compiled_program_exec::*;
/// Demand-driven probed `SparseCore` optimizer step evaluation and borrowed register execution planner.
///
mod sparsecore_borrowed_plan;
#[allow(clippy::wildcard_imports, unused_imports)]
use self::sparsecore_borrowed_plan::*;
/// `VmExecutionReport`, `SparseCoreOptimizer`, `SparseCoreVmState`, and `MultiCoreChipVmState`.
///
mod sparsecore_multicore_vm;
pub use self::sparsecore_multicore_vm::*;

/// Unit tests for virtual machine register execution and scratch pooling.
///
#[cfg(test)]
#[allow(clippy::indexing_slicing)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests;
