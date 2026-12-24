//! Tensor operation evaluation routines (`MXU`, `VALU`, `EUP`, and ICI collectives).
//!
//! Implements instruction bundle evaluation and collective execution for [`SimulatedTpuHal`].

#![allow(unused_imports)]

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

use super::SimulatedTpuHal;
use crate::compiler::{InstructionAttrs, TpuOpCode};
use crate::error::{LibTpuError, LibTpuResult};
use crate::types::{
    CollectiveReductionOp, DeviceAddress, DeviceId, ElementType, MemoryLayout, Shape,
};
use parking_lot::Mutex;
use smallvec::SmallVec;
use std::collections::BTreeMap;
use std::sync::{Arc, OnceLock};

/// Primary [`SimulatedTpuHal::eval_bundle_with_attrs`] dispatcher (`FlashAttention`..`DotGeneral`).
///
mod bundle_dispatch_head;
/// Secondary bundle dispatcher (`Iota`, `Slice`, `Gather`, `Compare`, `Select`, `CustomCall`).
///
mod bundle_dispatch_tail;
/// Variadic multi-output bundles (`Sort`, `TopK`, `argmax`), strided byte slicing, and parallel ALU.
///
mod control_flow_rng_fft;
/// Tensor permutation/transpose odometers, `DotGeneral`, `Ironwood` `MX`, and N-D `Convolution`.
///
mod dot_conv_contractions;
/// IEEE-754 `f64`/complex transcendentals, integer ALU, and SIMD `ThreeFry` range kernels.
///
mod elementwise_unary_binary;
/// Fused elementwise DAG evaluators, `SelectAndScatter`, and 32-bit radix `Sort` kernels.
///
mod fused_ext_bundles;
/// Multi-dimensional `Concatenate`, `Gather` (`GatherDimensionNumbers`), and `Scatter`.
///
mod slice_gather_scatter_sort;
/// Signed index decoding, `SparseCore` fused embedding updates, and `QR`/`Eigh`/`LU` linalg.
///
mod sparsecore_linalg_eval;
/// `ThreeFry2x32`, `Philox4x32-10`, transcendental math, and scalar unary/binary evaluators.
///
mod spmd_collective_rendezvous;
/// [`StridedReductionPlan`], [`SpmdCollectiveRendezvousEngine`], and custom-call registry.
///
mod strided_reductions;
/// `Reduce`, `ReduceWindow`, `Pad`, `DynamicSlice`, `DynamicUpdateSlice`, and `While`/`Conditional`.
///
mod windowed_reductions_pad;

#[allow(clippy::wildcard_imports, unused_imports)]
use self::bundle_dispatch_head::*;
#[allow(clippy::wildcard_imports, unused_imports)]
use self::bundle_dispatch_tail::*;
#[allow(clippy::wildcard_imports, unused_imports)]
use self::control_flow_rng_fft::*;
#[allow(clippy::wildcard_imports, unused_imports)]
use self::dot_conv_contractions::*;
#[allow(clippy::wildcard_imports, unused_imports)]
use self::elementwise_unary_binary::*;
#[allow(clippy::wildcard_imports, unused_imports)]
use self::fused_ext_bundles::*;
#[allow(clippy::wildcard_imports, unused_imports)]
use self::slice_gather_scatter_sort::*;
#[allow(clippy::wildcard_imports, unused_imports)]
use self::sparsecore_linalg_eval::*;
#[allow(clippy::wildcard_imports, unused_imports)]
use self::spmd_collective_rendezvous::*;
pub use self::strided_reductions::*;
#[allow(clippy::wildcard_imports, unused_imports)]
use self::windowed_reductions_pad::*;

/// Unit tests for tensor evaluation routines and SPMD collective rendezvous.
///
#[cfg(test)]
#[allow(clippy::indexing_slicing)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests;
