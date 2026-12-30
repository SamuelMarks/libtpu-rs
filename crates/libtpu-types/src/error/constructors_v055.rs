//! Outlined `#[cold]` constructors, diagnostic payloads, and `SiliconErrorEnvelopeProto`
//! wire encoders for `libtpu==0.0.55` (`PJRT_Api` `v0.120`) [`LibTpuError`] variants.

use super::{
    ErrorPayload, LibTpuError, MosaicDialectVersionDetail, RelocatableLinkerFixupDetail,
    StridedGatherErrorDetail,
};

impl LibTpuError {
    /// Constructs a [`LibTpuError::StridedGatherPlanInvalid`] error in an outlined cold frame.
    ///
    /// # Arguments
    ///
    /// * `element_size` - Element byte width (`StridedGatherProto.element_size`).
    /// * `src_byte_offset` - Starting signed byte offset (`StridedGatherProto.src_byte_offset`).
    /// * `src_byte_size` - Declared total source byte span (`StridedGatherProto.src_byte_size`).
    /// * `counts` - Per-dimension iteration extents (`StridedGatherProto.counts`).
    /// * `src_byte_strides` - Per-dimension signed byte strides (`StridedGatherProto.src_byte_strides`).
    /// * `host_buffer_len` - Actual byte length of the host source buffer.
    /// * `reason` - Detailed strided gather validation failure explanation.
    #[cold]
    #[inline(never)]
    #[must_use]
    pub fn strided_gather_plan_invalid(
        element_size: u64,
        src_byte_offset: i64,
        src_byte_size: i64,
        counts: Vec<i64>,
        src_byte_strides: Vec<i64>,
        host_buffer_len: usize,
        reason: String,
    ) -> Self {
        Self::StridedGatherPlanInvalid(Box::new(StridedGatherErrorDetail {
            element_size,
            src_byte_offset,
            src_byte_size,
            counts,
            src_byte_strides,
            host_buffer_len,
            reason,
        }))
    }

    /// Constructs a [`LibTpuError::MosaicDialectVersionUnsupported`] error in an outlined cold frame.
    ///
    /// # Arguments
    ///
    /// * `observed_version` - Observed Mosaic `tpu` container serialization version.
    /// * `max_supported_version` - Maximum version supported by this runtime (`24` in `0.0.55`).
    /// * `dialect_namespace` - Dialect namespace (`"tpu"` or `"mosaic_custom_call"`).
    /// * `reason` - Detailed compatibility diagnostic.
    #[cold]
    #[inline(never)]
    #[must_use]
    pub fn mosaic_dialect_version_unsupported(
        observed_version: u32,
        max_supported_version: u32,
        dialect_namespace: &'static str,
        reason: String,
    ) -> Self {
        Self::MosaicDialectVersionUnsupported(Box::new(MosaicDialectVersionDetail {
            observed_version,
            max_supported_version,
            dialect_namespace,
            reason,
        }))
    }

    /// Constructs a [`LibTpuError::RelocatableLinkerFixupFailed`] error in an outlined cold frame.
    ///
    /// # Arguments
    ///
    /// * `module_name` - Relocatable module or partial executable name.
    /// * `fixup_kind` - Raw `LinkerFixupOptions.FixupKind` discriminant.
    /// * `symbol_or_hlo_id` - Symbol name, HLO instruction ID, or module ID being rewritten.
    /// * `reason` - Detailed linker fixup failure explanation.
    #[cold]
    #[inline(never)]
    #[must_use]
    pub fn relocatable_linker_fixup_failed(
        module_name: String,
        fixup_kind: i32,
        symbol_or_hlo_id: String,
        reason: String,
    ) -> Self {
        Self::RelocatableLinkerFixupFailed(Box::new(RelocatableLinkerFixupDetail {
            module_name,
            fixup_kind,
            symbol_or_hlo_id,
            reason,
        }))
    }

    /// Appends structured `PJRT_Error_ForEachPayload` entries for `0.0.55` [`LibTpuError`] variants.
    ///
    /// # Arguments
    ///
    /// * `out` - Destination [`ErrorPayload`] vector.
    #[cold]
    #[inline(never)]
    pub(super) fn append_v055_payload(&self, out: &mut Vec<ErrorPayload>) {
        let (key, body) = match self {
            Self::StridedGatherPlanInvalid(d) => (
                "type.googleapis.com/xla.StridedGatherProto",
                format!(
                    "elem_bytes={},offset={},size={},counts={:?},strides={:?},host_len={},reason={}",
                    d.element_size,
                    d.src_byte_offset,
                    d.src_byte_size,
                    d.counts,
                    d.src_byte_strides,
                    d.host_buffer_len,
                    d.reason
                ),
            ),
            Self::MosaicDialectVersionUnsupported(d) => (
                "type.googleapis.com/tensorflow.tpu.CompilationResultProto",
                format!(
                    "dialect={},observed_version={},max_supported_version={},reason={}",
                    d.dialect_namespace, d.observed_version, d.max_supported_version, d.reason
                ),
            ),
            Self::RelocatableLinkerFixupFailed(d) => (
                "type.googleapis.com/platforms_deepsea.jellyfish.xdb.LinkerFixupOptions",
                format!(
                    "module={},fixup_kind={},target={},reason={}",
                    d.module_name, d.fixup_kind, d.symbol_or_hlo_id, d.reason
                ),
            ),
            _ => return self.append_vf_continuation_payload(out),
        };
        out.push(ErrorPayload::new(String::from(key), body.into_bytes()));
    }

    /// Encodes `0.0.55` [`LibTpuError`] variants into canonical `SiliconErrorEnvelopeProto` wire bytes.
    #[cold]
    #[inline(never)]
    #[must_use]
    pub(super) fn encode_v055_envelope_wire_bytes(&self) -> Option<Vec<u8>> {
        let pjrt_code = self.error_code().as_raw();
        let variant_tag: &str;
        let mut device_or_chip_id: u32 = 0;
        let mut fd_or_group: i32 = 0;
        let mut region_or_port: u32 = 0;
        let mut primary_addr: u64 = 0;
        let mut secondary_addr: u64 = 0;
        let mut expected_or_mask: u64 = 0;
        let mut observed_or_csr: u64 = 0;
        let subsystem: String;
        let context_label: String;
        let reason: &str;
        let mut strided_counts: &[i64] = &[];
        let mut strided_strides: &[i64] = &[];

        match self {
            Self::StridedGatherPlanInvalid(d) => {
                variant_tag = "StridedGatherPlanInvalid";
                primary_addr = d.element_size;
                secondary_addr = u64::from_ne_bytes(d.src_byte_offset.to_ne_bytes());
                expected_or_mask = u64::from_ne_bytes(d.src_byte_size.to_ne_bytes());
                observed_or_csr = d.host_buffer_len as u64;
                subsystem = String::new();
                context_label = String::new();
                strided_counts = &d.counts;
                strided_strides = &d.src_byte_strides;
                reason = &d.reason;
            }
            Self::MosaicDialectVersionUnsupported(d) => {
                variant_tag = "MosaicDialectVersionUnsupported";
                device_or_chip_id = d.observed_version;
                region_or_port = d.max_supported_version;
                subsystem = String::from(d.dialect_namespace);
                context_label = String::new();
                reason = &d.reason;
            }
            Self::RelocatableLinkerFixupFailed(d) => {
                variant_tag = "RelocatableLinkerFixupFailed";
                fd_or_group = d.fixup_kind;
                subsystem = d.module_name.clone();
                context_label = d.symbol_or_hlo_id.clone();
                reason = &d.reason;
            }
            _ => return self.encode_vf_continuation_envelope_wire_bytes(),
        }

        let mut buf = Vec::with_capacity(128);
        prost::encoding::string::encode(1, &String::from(variant_tag), &mut buf);
        prost::encoding::int32::encode(2, &pjrt_code, &mut buf);
        if device_or_chip_id != 0 {
            prost::encoding::uint32::encode(3, &device_or_chip_id, &mut buf);
        }
        if fd_or_group != 0 {
            prost::encoding::int32::encode(4, &fd_or_group, &mut buf);
        }
        if region_or_port != 0 {
            prost::encoding::uint32::encode(5, &region_or_port, &mut buf);
        }
        if primary_addr != 0 {
            prost::encoding::uint64::encode(6, &primary_addr, &mut buf);
        }
        if secondary_addr != 0 {
            prost::encoding::uint64::encode(7, &secondary_addr, &mut buf);
        }
        if expected_or_mask != 0 {
            prost::encoding::uint64::encode(8, &expected_or_mask, &mut buf);
        }
        if observed_or_csr != 0 {
            prost::encoding::uint64::encode(9, &observed_or_csr, &mut buf);
        }
        if !subsystem.is_empty() {
            prost::encoding::string::encode(10, &subsystem, &mut buf);
        }
        if !context_label.is_empty() {
            prost::encoding::string::encode(11, &context_label, &mut buf);
        }
        if !reason.is_empty() {
            prost::encoding::string::encode(13, &String::from(reason), &mut buf);
        }
        prost::encoding::int64::encode_packed(16, strided_counts, &mut buf);
        prost::encoding::int64::encode_packed(17, strided_strides, &mut buf);
        Some(buf)
    }
}
