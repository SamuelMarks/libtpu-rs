//! Pure-Rust backward-compatible `PJRT_Api` `v0.119` showcase delegator over `0.0.55` (`v0.120`).
//!
//! Preserves the `pjrt_v0119_showcase` binary target while delegating cleanly through
//! [`tpu::rust_ergonomic_api::run_pjrt_v0119_showcase`] to the `libtpu==0.0.55` (`PJRT_Api` `v0.120`)
//! runtime using the unified [`libtpu_core::error::LibTpuError`] error enum.

use libtpu_core::error::LibTpuError;
use tpu::rust_ergonomic_api::run_pjrt_v0119_showcase;

/// Runs the `PJRT_Api` `v0.119` (`libtpu==0.0.54`) showcase and prints the summary report.
///
/// # Errors
///
/// Returns [`LibTpuError`] if compilation, device buffer execution, or SDK telemetry fails.
fn main() -> Result<(), LibTpuError> {
    let summary = run_pjrt_v0119_showcase()?;
    println!("{summary}");
    Ok(())
}

#[cfg(test)]
mod tests {
    #[allow(clippy::wildcard_imports)]
    use super::*;

    /// Verifies that the `pjrt_v0119_showcase` entrypoint completes without error.
    #[test]
    fn test_pjrt_v0119_showcase_main() {
        assert!(main().is_ok());
    }
}
