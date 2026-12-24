//! Unified error model re-exported from [`libtpu_types::error`] and [`libtpu_proto::status_proto`].

pub use libtpu_proto::LibTpuErrorStatusProtoExt;
pub use libtpu_types::error::*;

#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    #[allow(clippy::wildcard_imports)]
    use super::*;

    #[test]
    fn test_tpu_core_status_silicon_error_roundtrip() {
        let sil_err = LibTpuError::vfio_container_attach_error(
            0,
            12,
            String::from("0000:00:04.0"),
            String::from("VFIO_SET_IOMMU"),
            Some(1),
            String::from("permission denied"),
        );
        let core_st = crate::driver::TpuCoreStatus::from_error(sil_err.clone());
        assert_eq!(core_st.to_result(), Err(sil_err));
        assert!(crate::driver::TpuCoreStatus::ok().to_result().is_ok());
        let mut raw_core_st = crate::driver::TpuCoreStatus::new(14, String::from("unavail"));
        raw_core_st.error = None;
        assert!(raw_core_st.to_result().is_err());
    }
}
