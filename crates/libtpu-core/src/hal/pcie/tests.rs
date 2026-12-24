//! Unit tests for `sysfs` `PCIe` enumeration, CSR probing, microcode/HIB handshakes, and chip bring-up.
#![allow(clippy::too_many_lines)]

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

/// HIB interrupt completion, pre-ungated silicon lease, and physical chip sequencer tests.
///
mod sequencer_bringup_tests;
/// `PCIe` capability bounds, post-FLR microcode, BAR0 PMU sampler, and authenticated HIB tests.
///
mod sysfs_csr_tests;
