//! Pure-Rust strongly-typed `libtpu==0.0.55` (`PJRT_Api` `v0.120`, `TpuRuntimeAbi` `v168`) showcase example.
//!
//! Demonstrates `GetPjrtApi` `v0.120` (`1,144` B, `138` slots), `PJRT_AbiVersion_Extension`
//! (`0.0.55`, `TpuRuntimeAbi` `v168`, `ext_type = 20`), `StableHLO` `v1.27.4` + Mosaic `v24`
//! compilation, TPU buffer execution, and `GetLibtpuSdkApi` hardware telemetry using the unified
//! [`libtpu_core::error::LibTpuError`] error enum with zero unwrap or panic macros.

use libtpu_core::error::LibTpuError;
use tpu::rust_ergonomic_api::run_pjrt_v0120_showcase;

/// Runs the `PJRT_Api` `v0.120` (`libtpu==0.0.55`) showcase and prints the summary report.
///
/// # Errors
///
/// Returns [`LibTpuError`] if compilation, device buffer execution, or SDK telemetry fails.
fn main() -> Result<(), LibTpuError> {
    let summary = run_pjrt_v0120_showcase()?;
    println!("{summary}");
    Ok(())
}

#[cfg(test)]
mod tests {
    //! Unit tests for the `pjrt_v0120_showcase` example entrypoint.

    #[allow(clippy::wildcard_imports)]
    use super::*;

    /// Verifies that the `pjrt_v0120_showcase` entrypoint completes without error.
    #[test]
    fn test_pjrt_v0120_showcase_main() {
        assert!(main().is_ok());
    }
}
