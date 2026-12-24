//! Unit test suite for [`TpuInitConfig`] CLI flags, environment maps, and `sysfs` discovery.
#![allow(clippy::too_many_lines)]

#[allow(clippy::wildcard_imports)]
use super::*;

/// Compilation environment protobuf, invalid flag rejection, and execution target mode tests.
///
mod env_validation_tests;
/// Bounds parsing, `from_env_map`, GCE `tpu-env`, and `sysfs` auto-discovery tests.
///
mod flag_parsing_tests;
/// Post-`v0.0.54` HIB lease, `SparseCore` SG-DMA, pod ring chunk, and donated host alias flag tests.
///
mod post_v054_flag_tests;
