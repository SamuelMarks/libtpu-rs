//! Unit tests for `SwiGluBackward`, `RMSNormBackward + Residual`, and all 6 [`FusedOptimizerKind`]s.

#![allow(clippy::too_many_lines, unused_imports)]

#[allow(clippy::wildcard_imports)]
use super::*;
use crate::proto::{FrontendAttributes, HloComputationProto, HloInstructionProto};

/// Analytical gradient parity tests for `SwiGluBackward`, `RMSNormBackward`, and 6 optimizers.
///
mod bwd_kernels_optimizer_tests;
/// Unit tests for `Select`/`Rsqrt` backward branches and whole-step donation guards.
///
mod donation_guard_branch_tests;
