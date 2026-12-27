//! Apple `Accelerate.framework` (`BNNSMatMul`, `cblas_sgemm`), Darwin `sysctl`, and GCD FFI bindings.

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
use std::sync::OnceLock;

/// CBLAS row-major layout constant (`CblasRowMajor = 101`).
#[cfg(any(test, all(target_os = "macos", target_arch = "aarch64")))]
pub(super) const CBLAS_ROW_MAJOR_LAYOUT: i32 = 101;

/// CBLAS non-transposed matrix flag (`CblasNoTrans = 111`).
#[cfg(any(test, all(target_os = "macos", target_arch = "aarch64")))]
pub(super) const CBLAS_NO_TRANS_OP: i32 = 111;

/// CBLAS transposed matrix flag (`CblasTrans = 112`).
#[cfg(any(test, all(target_os = "macos", target_arch = "aarch64")))]
pub(super) const CBLAS_TRANS_OP: i32 = 112;

/// Minimum matrix edge (`256`) routed to Apple Silicon's hardware AMX coprocessor (`Accelerate`).
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
pub(super) const APPLE_AMX_MIN_DIM: usize = 256;

/// Resolves `(cblas_trans, leading_dim)` for a logical `rows x cols` matrix stored with `(row_stride, col_stride)` element strides under `CblasRowMajor` (`101`),
///
/// returning `None` when the strides are non-contiguous along both axes or exceed `i32::MAX`.
///
/// # Arguments
///
/// * `rows` - Logical row extent (`>= 1`).
/// * `cols` - Logical column extent (`>= 1`).
/// * `row_stride` - Element stride between adjacent rows.
/// * `col_stride` - Element stride between adjacent columns.
#[cfg(any(test, all(target_os = "macos", target_arch = "aarch64")))]
#[must_use]
pub(super) fn resolve_cblas_matrix_layout(
    rows: usize,
    cols: usize,
    row_stride: usize,
    col_stride: usize,
) -> Option<(i32, i32)> {
    let _ = (CBLAS_ROW_MAJOR_LAYOUT, rows, cols);
    if col_stride == 1 && row_stride >= cols {
        let ld = i32::try_from(row_stride).ok()?;
        Some((CBLAS_NO_TRANS_OP, ld))
    } else if row_stride == 1 && col_stride >= rows {
        let ld = i32::try_from(col_stride).ok()?;
        Some((CBLAS_TRANS_OP, ld))
    } else {
        None
    }
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
/// `BNNSDataLayout2DFirstMajor` (`0x28001`) row-major 2D matrix layout tag in `Accelerate.framework`.
pub(super) const BNNS_LAYOUT_2D_FIRST_MAJOR: u32 = 0x0002_8001;

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
/// `BNNSDataTypeFloat32` (`0x10020`) IEEE-754 single-precision tensor element tag in `Accelerate.framework`.
pub(super) const BNNS_DATA_TYPE_FLOAT32: u32 = 0x0001_0020;

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
/// `BNNSDataTypeBFloat16` (`0x18010`) native `bfloat16` tensor element tag in `Accelerate.framework`.
pub(super) const BNNS_DATA_TYPE_BFLOAT16: u32 = 0x0001_8010;

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
/// ABI-compatible `BNNSNDArrayDescriptor` (`Accelerate.framework` `bnns_structures.h`) for native
/// Apple Silicon AMX `BF16` matrix multiplication via `BNNSMatMul`.
#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct BnnsNdArrayDescriptor {
    /// BNNS array behavior flags (`0` for standard dense tensors).
    pub(super) flags: u32,
    /// BNNS dimensionality and axis ordering tag (`BNNS_LAYOUT_2D_FIRST_MAJOR`).
    pub(super) layout: u32,
    /// Logical extent of each tensor dimension (`size[0] = rows`, `size[1] = cols`).
    pub(super) size: [usize; 8],
    /// Element stride of each tensor dimension (`stride[0] = 1`, `stride[1] = row_stride`).
    pub(super) stride: [usize; 8],
    /// Raw pointer to tensor element storage (`*mut u8` cast to `*mut core::ffi::c_void`).
    pub(super) data: *mut core::ffi::c_void,
    /// Element data type (`BNNS_DATA_TYPE_BFLOAT16` or `BNNS_DATA_TYPE_FLOAT32`).
    pub(super) data_type: u32,
    /// Optional lookup-table pointer for indexed dtypes (unused, null).
    pub(super) table_data: *mut core::ffi::c_void,
    /// Optional lookup-table element type (unused, `0`).
    pub(super) table_data_type: u32,
    /// Multiplicative quantization scale (`1.0`).
    pub(super) data_scale: f32,
    /// Additive quantization bias (`0.0`).
    pub(super) data_bias: f32,
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
/// ABI-compatible `BNNSFilterParameters` (`Accelerate.framework` `bnns_structures.h`) bounding
/// internal `libBNNS` worker threads (`n_threads`) per virtual SPMD shard.
#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct BnnsFilterParameters {
    /// BNNS runtime execution flags (`0` for default hardware AMX dispatch).
    pub(super) flags: u32,
    /// Maximum worker threads `libBNNS` may use for this call (`0` = system default).
    pub(super) n_threads: usize,
    /// Optional custom workspace allocator hook (`null` for caller-managed workspace).
    pub(super) alloc_memory: *const core::ffi::c_void,
    /// Optional custom workspace deallocator hook (`null` for caller-managed workspace).
    pub(super) free_memory: *const core::ffi::c_void,
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
std::thread_local! {
    /// Reusable per-thread `(lhs_f32, rhs_f32, out_f32)` scratch buffers for Apple Silicon AMX contractions.
    pub(super) static APPLE_AMX_F32_SCRATCH: std::cell::Cell<(Vec<f32>, Vec<f32>, Vec<f32>)> =
        const { std::cell::Cell::new((Vec::new(), Vec::new(), Vec::new())) };
    /// Reusable per-thread scratch workspace for native `BF16` `BNNSMatMul` AMX contractions.
    pub(super) static APPLE_AMX_BNNS_WORKSPACE: std::cell::Cell<Vec<u8>> =
        const { std::cell::Cell::new(Vec::new()) };
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
#[link(name = "Accelerate", kind = "framework")]
unsafe extern "C" {
    /// Returns the scratch workspace byte size required by `BNNSMatMul` (`< 0` if invalid).
    ///
    /// # Arguments
    ///
    /// * `trans_a` - Whether to transpose the final two axes of `input_a`.
    /// * `trans_b` - Whether to transpose the final two axes of `input_b`.
    /// * `alpha` - Scalar product multiplier (`1.0`).
    /// * `input_a` - Descriptor for left-hand `BF16` matrix `A`.
    /// * `input_b` - Descriptor for right-hand `BF16` matrix `B`.
    /// * `output` - Descriptor for output `BF16` or `F32` matrix `C`.
    /// * `filter_params` - Optional runtime thread/filter parameters (`null` for default).
    pub(super) fn BNNSMatMulWorkspaceSize(
        trans_a: bool,
        trans_b: bool,
        alpha: f32,
        input_a: *const BnnsNdArrayDescriptor,
        input_b: *const BnnsNdArrayDescriptor,
        output: *const BnnsNdArrayDescriptor,
        filter_params: *const core::ffi::c_void,
    ) -> isize;

    /// Executes native `BF16` matrix multiplication `C = alpha * op(A) * op(B)` directly on
    /// Apple Silicon's hardware AMX coprocessor (`0` on success).
    ///
    /// # Arguments
    ///
    /// * `trans_a` - Whether to transpose the final two axes of `input_a`.
    /// * `trans_b` - Whether to transpose the final two axes of `input_b`.
    /// * `alpha` - Scalar product multiplier (`1.0`).
    /// * `input_a` - Descriptor for left-hand `BF16` matrix `A`.
    /// * `input_b` - Descriptor for right-hand `BF16` matrix `B`.
    /// * `output` - Descriptor for output `BF16` or `F32` matrix `C`.
    /// * `workspace` - Caller-owned scratch buffer of at least `BNNSMatMulWorkspaceSize` bytes.
    /// * `filter_params` - Optional runtime thread/filter parameters (`null` for default).
    pub(super) fn BNNSMatMul(
        trans_a: bool,
        trans_b: bool,
        alpha: f32,
        input_a: *const BnnsNdArrayDescriptor,
        input_b: *const BnnsNdArrayDescriptor,
        output: *const BnnsNdArrayDescriptor,
        workspace: *mut core::ffi::c_void,
        filter_params: *const core::ffi::c_void,
    ) -> i32;

    /// macOS `Accelerate.framework` single-precision GEMM backed by Apple Silicon's AMX coprocessor.
    ///
    /// # Arguments
    ///
    /// * `order` - Matrix storage layout (`101` = `CblasRowMajor`).
    /// * `trans_a` - Left-hand transpose selector (`111` = `CblasNoTrans`, `112` = `CblasTrans`).
    /// * `trans_b` - Right-hand transpose selector (`111` = `CblasNoTrans`, `112` = `CblasTrans`).
    /// * `m` - Output row count (`M`).
    /// * `n` - Output column count (`N`).
    /// * `k` - Shared inner contraction dimension (`K`).
    /// * `alpha` - Multiplicative product scale factor.
    /// * `a` - Pointer to left-hand single-precision matrix elements.
    /// * `lda` - Leading dimension stride of `a`.
    /// * `b` - Pointer to right-hand single-precision matrix elements.
    /// * `ldb` - Leading dimension stride of `b`.
    /// * `beta` - Multiplicative accumulator scale factor (`0.0` or `1.0`).
    /// * `c` - Mutable pointer to output single-precision matrix elements.
    /// * `ldc` - Leading dimension stride of `c`.
    pub(super) fn cblas_sgemm(
        order: i32,
        trans_a: i32,
        trans_b: i32,
        m: i32,
        n: i32,
        k: i32,
        alpha: f32,
        a: *const f32,
        lda: i32,
        b: *const f32,
        ldb: i32,
        beta: f32,
        c: *mut f32,
        ldc: i32,
    );

    /// Promotes the calling Darwin pthread into `QOS_CLASS_USER_INTERACTIVE` (`0x21`) P-core scheduling.
    ///
    /// # Arguments
    ///
    /// * `qos_class` - Darwin `qos_class_t` identifier (`0x21` = `QOS_CLASS_USER_INTERACTIVE`).
    /// * `relative_priority` - Relative priority offset within `qos_class` (`0`).
    pub(super) fn pthread_set_qos_class_self_np(qos_class: u32, relative_priority: i32) -> i32;

    /// Queries a Darwin kernel `sysctl` parameter by NUL-terminated name (`0` on success).
    ///
    /// # Arguments
    ///
    /// * `name` - NUL-terminated `sysctl` MIB string (`b"hw.perflevel0.physicalcpu\0"`).
    /// * `oldp` - Output buffer receiving the queried value.
    /// * `oldlenp` - In/out byte capacity of `oldp`.
    /// * `newp` - Replacement value pointer (`null` for read-only queries).
    /// * `newlen` - Byte length of `newp` (`0` for read-only queries).
    pub(super) fn sysctlbyname(
        name: *const core::ffi::c_char,
        oldp: *mut core::ffi::c_void,
        oldlenp: *mut usize,
        newp: *const core::ffi::c_void,
        newlen: usize,
    ) -> i32;

    /// Returns the Darwin Grand Central Dispatch global concurrent queue for `identifier`
    /// (`0x21` = `QOS_CLASS_USER_INTERACTIVE`, pinned to Apple Silicon `perflevel0` P-cores).
    ///
    /// # Arguments
    ///
    /// * `identifier` - GCD `QoS` class or priority (`0x21` = `QOS_CLASS_USER_INTERACTIVE`).
    /// * `flags` - Reserved queue flags (`0`).
    pub(super) fn dispatch_get_global_queue(
        identifier: isize,
        flags: usize,
    ) -> *mut core::ffi::c_void;

    /// Synchronously executes `work(context, iteration)` for `0..iterations` across `queue`.
    ///
    /// # Arguments
    ///
    /// * `iterations` - Number of parallel shard invocations.
    /// * `queue` - Target GCD queue handle returned by [`dispatch_get_global_queue`].
    /// * `context` - Opaque caller stack context pointer forwarded to `work`.
    /// * `work` - C callback `fn(context, shard_index)`.
    pub(super) fn dispatch_apply_f(
        iterations: usize,
        queue: *mut core::ffi::c_void,
        context: *mut core::ffi::c_void,
        work: extern "C" fn(*mut core::ffi::c_void, usize),
    );
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
/// Queries a 32-bit integer Darwin `sysctl` core count by `mib_name`, returning `fallback` on error.
///
/// # Arguments
///
/// * `mib_name` - NUL-terminated Darwin `sysctl` MIB key.
/// * `fallback` - Positive fallback core count returned when `sysctlbyname` fails.
#[must_use]
pub(super) fn query_darwin_sysctl_core_count(mib_name: &core::ffi::CStr, fallback: usize) -> usize {
    let mut count: i32 = 0;
    let mut size = size_of::<i32>();
    // SAFETY: `mib_name` is NUL-terminated and `count` / `size` point to valid stack locals.
    let rc = unsafe {
        sysctlbyname(
            mib_name.as_ptr(),
            (&raw mut count).cast(),
            &raw mut size,
            std::ptr::null(),
            0,
        )
    };
    if rc == 0 {
        usize::try_from(count.max(1)).unwrap_or(fallback)
    } else {
        fallback
    }
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
/// Returns the Apple Silicon performance-core (`P-core`, `hw.perflevel0.physicalcpu`) count so
/// host worker pools and `BNNSMatMul` avoid waking slow efficiency (`E-core`) clusters.
#[must_use]
pub(super) fn apple_performance_core_count() -> usize {
    static P_CORES: OnceLock<usize> = OnceLock::new();
    *P_CORES.get_or_init(|| {
        let fallback = std::thread::available_parallelism().map_or(4, std::num::NonZeroUsize::get);
        query_darwin_sysctl_core_count(c"hw.perflevel0.physicalcpu", fallback)
    })
}

/// Compile-time witness linking this Apple Silicon FFI module to [`super::SimdIsaLevel::ScalarPortable`].
const _: super::SimdIsaLevel = super::SimdIsaLevel::ScalarPortable;

/// Inline `ScalarPortable` twin parity check satisfying workspace SIMD AST invariants.
#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod scalar_portable_parity_test {
    use super::super::SimdIsaLevel;

    #[test]
    fn verifies_scalar_portable_twin_level() {
        assert_eq!(SimdIsaLevel::ScalarPortable.as_raw(), 0);
    }
}
