//! Outlined `#[cold]` constructors and payload encoders for `WebGPU`, `WGSL`, and `WebAssembly` [`LibTpuError`] variants.

use super::{
    ErrorPayload, LibTpuError, WasmRuntimeUnsupportedDetail, WebGpuAdapterUnavailableDetail,
    WebGpuDeviceExecutionDetail, WgslShaderLoweringDetail, WgslVliwBitstreamTrapDetail,
};

impl LibTpuError {
    /// Constructs a [`LibTpuError::WebGpuAdapterUnavailable`] error.
    ///
    /// # Arguments
    ///
    /// * `power_preference` - Requested power preference (`"high_performance"` or `"low_power"`).
    /// * `backend_mask` - Candidate backend API mask label.
    /// * `fallback_active` - Whether fallback to `VirtualVfioGasketDevice` is active.
    /// * `reason` - Adapter discovery failure diagnostic.
    #[cold]
    #[inline(never)]
    #[must_use]
    pub fn webgpu_adapter_unavailable(
        power_preference: &'static str,
        backend_mask: &'static str,
        fallback_active: bool,
        reason: String,
    ) -> Self {
        Self::WebGpuAdapterUnavailable(Box::new(WebGpuAdapterUnavailableDetail {
            power_preference,
            backend_mask,
            fallback_active,
            reason,
        }))
    }

    /// Constructs a [`LibTpuError::WebGpuDeviceExecutionError`] error.
    ///
    /// # Arguments
    ///
    /// * `device_id` - Logical TPU device ordinal.
    /// * `operation` - Failing `WebGPU` / `wgpu` operation label.
    /// * `buffer_bytes` - Requested buffer or dispatch byte size.
    /// * `adapter_limit_bytes` - Adapter byte limit (`0` if non-limit failure).
    /// * `reason` - Execution failure diagnostic.
    #[cold]
    #[inline(never)]
    #[must_use]
    pub fn webgpu_device_execution_error(
        device_id: u32,
        operation: &'static str,
        buffer_bytes: u64,
        adapter_limit_bytes: u64,
        reason: String,
    ) -> Self {
        Self::WebGpuDeviceExecutionError(Box::new(WebGpuDeviceExecutionDetail {
            device_id,
            operation,
            buffer_bytes,
            adapter_limit_bytes,
            reason,
        }))
    }

    /// Constructs a [`LibTpuError::WgslShaderLoweringError`] error.
    ///
    /// # Arguments
    ///
    /// * `opcode` - Symbolic `TpuOpCode` mnemonic.
    /// * `element_type` - Symbolic `ElementType` mnemonic.
    /// * `bundle_index` - Zero-based bundle index in `CompiledProgram`.
    /// * `reason` - WGSL lowering diagnostic.
    #[cold]
    #[inline(never)]
    #[must_use]
    pub fn wgsl_shader_lowering_error(
        opcode: &'static str,
        element_type: &'static str,
        bundle_index: usize,
        reason: String,
    ) -> Self {
        Self::WgslShaderLoweringError(Box::new(WgslShaderLoweringDetail {
            opcode,
            element_type,
            bundle_index,
            reason,
        }))
    }

    /// Constructs a [`LibTpuError::WgslVliwBitstreamTrap`] error.
    ///
    /// # Arguments
    ///
    /// * `isa_code` - Short ISA codec mnemonic (`"jfc"`..`"iwc"`, `"sc_v2"`, `"sc_v3"`).
    /// * `core_id` - Virtual core ordinal.
    /// * `pc_byte_offset` - Faulting byte offset in `IMEM`.
    /// * `trap_kind` - Symbolic trap classification.
    /// * `expected_byte` - Expected magic or `HighwayHash64` tag byte.
    /// * `observed_byte` - Observed byte read from `IMEM`.
    /// * `reason` - Trap diagnostic explanation.
    #[cold]
    #[inline(never)]
    #[must_use]
    pub fn wgsl_vliw_bitstream_trap(
        isa_code: &'static str,
        core_id: u32,
        pc_byte_offset: u32,
        trap_kind: &'static str,
        expected_byte: u8,
        observed_byte: u8,
        reason: String,
    ) -> Self {
        Self::WgslVliwBitstreamTrap(Box::new(WgslVliwBitstreamTrapDetail {
            isa_code,
            core_id,
            pc_byte_offset,
            trap_kind,
            expected_byte,
            observed_byte,
            reason,
        }))
    }

    /// Constructs a [`LibTpuError::WasmRuntimeUnsupported`] error.
    ///
    /// # Arguments
    ///
    /// * `target_triple` - Compilation target triple string.
    /// * `feature` - Unsupported host capability identifier.
    /// * `reason` - Diagnostic explanation.
    #[cold]
    #[inline(never)]
    #[must_use]
    pub fn wasm_runtime_unsupported(
        target_triple: &'static str,
        feature: &'static str,
        reason: String,
    ) -> Self {
        Self::WasmRuntimeUnsupported(Box::new(WasmRuntimeUnsupportedDetail {
            target_triple,
            feature,
            reason,
        }))
    }

    /// Appends structured `PJRT_Error_ForEachPayload` entries for `WebGPU`, `WGSL`, and Wasm variants.
    ///
    /// # Arguments
    ///
    /// * `out` - Destination [`ErrorPayload`] vector.
    #[cold]
    #[inline(never)]
    pub(super) fn append_web_wgsl_payload(&self, out: &mut Vec<ErrorPayload>) {
        let (key, body) = match self {
            Self::WebGpuAdapterUnavailable(d) => (
                "type.googleapis.com/xla.TpuWebGpuAdapterPayload",
                format!(
                    "power={},backends={},fallback={},reason={}",
                    d.power_preference, d.backend_mask, d.fallback_active, d.reason
                ),
            ),
            Self::WebGpuDeviceExecutionError(d) => (
                "type.googleapis.com/xla.TpuWebGpuExecutionPayload",
                format!(
                    "device={},op={},bytes={},limit={},reason={}",
                    d.device_id, d.operation, d.buffer_bytes, d.adapter_limit_bytes, d.reason
                ),
            ),
            Self::WgslShaderLoweringError(d) => (
                "type.googleapis.com/tensorflow.tpu.CompilationResultProto",
                format!(
                    "wgsl_op={},dtype={},bundle={},reason={}",
                    d.opcode, d.element_type, d.bundle_index, d.reason
                ),
            ),
            Self::WgslVliwBitstreamTrap(d) => (
                "type.googleapis.com/xla.TpuWgslVliwTrapPayload",
                format!(
                    "isa={},core={},pc={:#x},trap={},exp={:#04x},obs={:#04x},reason={}",
                    d.isa_code,
                    d.core_id,
                    d.pc_byte_offset,
                    d.trap_kind,
                    d.expected_byte,
                    d.observed_byte,
                    d.reason
                ),
            ),
            Self::WasmRuntimeUnsupported(d) => (
                "type.googleapis.com/xla.TpuWasmRuntimePayload",
                format!(
                    "target={},feature={},reason={}",
                    d.target_triple, d.feature, d.reason
                ),
            ),
            _ => return self.append_provenance_audit_payload(out),
        };
        out.push(ErrorPayload::new(String::from(key), body.into_bytes()));
    }

    /// Encodes `WebGPU`, `WGSL`, and Wasm [`LibTpuError`] variants into canonical `SiliconErrorEnvelopeProto` wire bytes.
    #[cold]
    #[inline(never)]
    #[must_use]
    pub(super) fn encode_web_wgsl_envelope_wire_bytes(&self) -> Option<Vec<u8>> {
        let pjrt_code = self.error_code().as_raw();
        let variant_tag: &str;
        let mut device_or_chip_id: u32 = 0;
        let mut region_or_port: u32 = 0;
        let mut primary_addr: u64 = 0;
        let mut secondary_addr: u64 = 0;
        let mut expected_or_mask: u64 = 0;
        let mut observed_or_csr: u64 = 0;
        let subsystem: &str;
        let mut context_label = "";
        let reason: &str;

        match self {
            Self::WebGpuAdapterUnavailable(d) => {
                variant_tag = "WebGpuAdapterUnavailable";
                region_or_port = u32::from(d.fallback_active);
                subsystem = d.power_preference;
                context_label = d.backend_mask;
                reason = &d.reason;
            }
            Self::WebGpuDeviceExecutionError(d) => {
                variant_tag = "WebGpuDeviceExecutionError";
                device_or_chip_id = d.device_id;
                primary_addr = d.buffer_bytes;
                expected_or_mask = d.adapter_limit_bytes;
                subsystem = d.operation;
                reason = &d.reason;
            }
            Self::WgslShaderLoweringError(d) => {
                variant_tag = "WgslShaderLoweringError";
                primary_addr = d.bundle_index as u64;
                subsystem = d.opcode;
                context_label = d.element_type;
                reason = &d.reason;
            }
            Self::WgslVliwBitstreamTrap(d) => {
                variant_tag = "WgslVliwBitstreamTrap";
                device_or_chip_id = d.core_id;
                primary_addr = u64::from(d.pc_byte_offset);
                expected_or_mask = u64::from(d.expected_byte);
                observed_or_csr = u64::from(d.observed_byte);
                subsystem = d.isa_code;
                context_label = d.trap_kind;
                reason = &d.reason;
            }
            Self::WasmRuntimeUnsupported(d) => {
                variant_tag = "WasmRuntimeUnsupported";
                subsystem = d.target_triple;
                context_label = d.feature;
                secondary_addr = 1;
                reason = &d.reason;
            }
            _ => return self.encode_provenance_audit_envelope_wire_bytes(),
        }

        let mut buf = Vec::with_capacity(128);
        prost::encoding::string::encode(1, &String::from(variant_tag), &mut buf);
        prost::encoding::int32::encode(2, &pjrt_code, &mut buf);
        if device_or_chip_id != 0 {
            prost::encoding::uint32::encode(3, &device_or_chip_id, &mut buf);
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
            prost::encoding::string::encode(10, &String::from(subsystem), &mut buf);
        }
        if !context_label.is_empty() {
            prost::encoding::string::encode(11, &String::from(context_label), &mut buf);
        }
        if !reason.is_empty() {
            prost::encoding::string::encode(13, &String::from(reason), &mut buf);
        }
        Some(buf)
    }
}
