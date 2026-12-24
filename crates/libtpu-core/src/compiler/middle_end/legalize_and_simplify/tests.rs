//! Unit tests for HLO legalization, algebraic/constant simplifiers, CSE, DCE, and CSR tables.

#![allow(clippy::too_many_lines, unused_imports)]

#[allow(clippy::wildcard_imports)]
use super::*;
use crate::proto::HloSliceDimensionsProto as SliceDimensions;

/// Helper creating an `F32` [`ShapeProto`] with `dims`.
///
/// # Arguments
///
/// * `dims` - Tensor dimension extents.
pub(super) fn f32_shape(dims: &[i64]) -> ShapeProto {
    make_tensor_shape(PrimitiveType::F32 as i32, dims.to_vec())
}

/// Helper creating an `S32` [`ShapeProto`] with `dims`.
///
/// # Arguments
///
/// * `dims` - Tensor dimension extents.
pub(super) fn s32_shape(dims: &[i64]) -> ShapeProto {
    make_tensor_shape(PrimitiveType::S32 as i32, dims.to_vec())
}

/// Unit tests for HLO identity matrix recognition and `iota` axis matching helpers.
///
mod identity_iota_helper_tests;
/// Unit tests for eye-dot algebraic folding, outer-product gathers, CSE, and CSR slots.
///
mod simplifier_cse_csr_tests;
