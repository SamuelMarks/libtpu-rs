//! Strongly-typed `libtpu==0.0.55` (`PJRT_Api` `v0.120`, `TpuRuntimeAbi` `v168`, `StableHLO`
//! `v1.27.4`) domain newtypes, algebraic enums, and checked `StridedGatherSpec` host-gather plans.

use std::num::NonZeroUsize;

use derive_more::{Display, From, Into};
use num_enum::{IntoPrimitive, TryFromPrimitive};
use smallvec::SmallVec;

use crate::error::{LibTpuError, LibTpuResult};

/// Strongly-typed `base_abi_version` inside `current_tpu_runtime_abi.binarypb` (`TpuRuntimeBaseAbiVersion`).
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Display, From, Into)]
#[display("tpu_runtime_abi_v{_0}")]
pub struct TpuRuntimeBaseAbiVersion(pub i64);

impl TpuRuntimeBaseAbiVersion {
    /// Base runtime ABI version in `libtpu==0.0.53.x` (`166`).
    pub const V166: Self = Self(166);
    /// Base runtime ABI version in `libtpu==0.0.54` (`167`).
    pub const V167: Self = Self(167);
    /// Base runtime ABI version in `libtpu==0.0.55` (`168` / `TPU_RUNTIME_ABI_V168`).
    pub const V168: Self = Self(168);
    /// Current runtime ABI version targeted by `libtpu-rs` (`168`).
    pub const CURRENT: Self = Self::V168;

    /// Returns `true` when an AOT executable compiled for `self` is backward-compatible with `CURRENT`.
    #[must_use]
    pub const fn is_backward_compatible(self) -> bool {
        self.0 >= Self::V166.0 && self.0 <= Self::CURRENT.0
    }
}

/// Validated 64-character lowercase hex `deepsea_compiler_hash.txt` digest (`DeepSeaCompilerHash`).
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Display)]
#[display("{_0}")]
pub struct DeepSeaCompilerHash(String);

impl DeepSeaCompilerHash {
    /// Official `deepsea_compiler_hash.txt` embedded in `libtpu==0.0.53.1`–`0.0.53.3`.
    pub const V0_0_53_HEX: &'static str =
        "f84a06ff88d86dee0671954c599f27eef7633769f4a591870a4e33a1da19ec33";
    /// Official `deepsea_compiler_hash.txt` embedded in `libtpu==0.0.54`.
    pub const V0_0_54_HEX: &'static str =
        "f4add8d02efa78807fe870245f26bb6be233a5d2e08452d8d51d1b029045ecb7";
    /// Official `deepsea_compiler_hash.txt` embedded in `libtpu==0.0.55`.
    pub const V0_0_55_HEX: &'static str =
        "e3fedae1b04f1445cadc8008bb463434fe254ea86dd467c0b06c3e4e06256b92";

    /// Parses and validates a 64-character lowercase hexadecimal `DeepSea` compiler hash.
    ///
    /// # Arguments
    ///
    /// * `hex_str` - Candidate 64-char lowercase hexadecimal digest string.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::InvalidArgument`] if `hex_str` is not 64 lowercase hex ASCII characters.
    pub fn parse(hex_str: &str) -> LibTpuResult<Self> {
        let trimmed = hex_str.trim();
        if trimmed.len() != 64
            || !trimmed
                .bytes()
                .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
        {
            return Err(LibTpuError::InvalidArgument {
                parameter: "deepsea_compiler_hash",
                reason: format!("expected 64 lowercase hex characters, got '{trimmed}'"),
            });
        }
        Ok(Self(String::from(trimmed)))
    }

    /// Returns the underlying 64-character lowercase hex digest slice.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }

    /// Returns `true` if `self` matches `0.0.55`, `0.0.54`, or `0.0.53.x` official compiler hashes.
    #[must_use]
    pub fn is_known_compatible(&self) -> bool {
        matches!(
            self.0.as_str(),
            Self::V0_0_55_HEX | Self::V0_0_54_HEX | Self::V0_0_53_HEX
        )
    }
}

/// Strongly-typed Pallas Mosaic `tpu` dialect serialization container version (`MosaicDialectVersion`).
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Display, From, Into)]
#[display("mosaic_v{_0}")]
pub struct MosaicDialectVersion(pub u32);

impl MosaicDialectVersion {
    /// Minimum supported Mosaic `tpu` container serialization version (`1`).
    pub const MIN_SUPPORTED: Self = Self(1);
    /// Maximum Mosaic `tpu` container serialization version in `libtpu==0.0.54` (`22`).
    pub const MAX_SUPPORTED_0_0_54: Self = Self(22);
    /// Maximum Mosaic `tpu` container serialization version in `libtpu==0.0.55` (`24`, covering JAX `0.12.2` `v23`/`v24`).
    pub const MAX_SUPPORTED_0_0_55: Self = Self(24);

    /// Validates that `self` lies within `1..=MAX_SUPPORTED_0_0_55`.
    ///
    /// # Arguments
    ///
    /// * `dialect_namespace` - Dialect namespace label (`"tpu"` or `"mosaic_custom_call"`).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::MosaicDialectVersionUnsupported`] if `self == 0` or `self > MAX_SUPPORTED_0_0_55`.
    pub fn validate(self, dialect_namespace: &'static str) -> LibTpuResult<Self> {
        if self.0 < Self::MIN_SUPPORTED.0 || self.0 > Self::MAX_SUPPORTED_0_0_55.0 {
            return Err(LibTpuError::mosaic_dialect_version_unsupported(
                self.0,
                Self::MAX_SUPPORTED_0_0_55.0,
                dialect_namespace,
                format!(
                    "Mosaic version {} outside supported range {}..={}",
                    self.0,
                    Self::MIN_SUPPORTED.0,
                    Self::MAX_SUPPORTED_0_0_55.0
                ),
            ));
        }
        Ok(self)
    }
}

/// Strongly-typed `0.0.55` relocatable linker metadata rewrite policy (`LinkerFixupOptions.FixupKind`).
#[repr(i32)]
#[derive(
    Debug,
    Clone,
    Copy,
    PartialEq,
    Eq,
    PartialOrd,
    Ord,
    Hash,
    Display,
    IntoPrimitive,
    TryFromPrimitive,
)]
pub enum LinkerFixupKind {
    /// Leave HLO metadata unaltered during relocatable linking (`NO_REWRITE = 0`).
    #[display("NO_REWRITE")]
    NoRewrite = 0,
    /// Rewrite textual HLO representation strings (`HLO_STRING = 1`).
    #[display("HLO_STRING")]
    HloString = 1,
    /// Rewrite serialized `xla.HloInstructionProto` identifiers (`HLO_INSTRUCTION_PROTO = 2`).
    #[display("HLO_INSTRUCTION_PROTO")]
    HloInstructionProto = 2,
    /// Rewrite enclosing `HloModuleProto` unique module ID (`HLO_MODULE_ID = 3`).
    #[display("HLO_MODULE_ID")]
    HloModuleId = 3,
}

/// Strongly-typed LLO structured DMA locality annotation scope (`DmaLocalityAnnotationProto`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Display)]
pub enum DmaLocalityScope {
    /// Transfer remains strictly within a single logical device (`is_chip_local && is_device_local`).
    #[display("device_local")]
    DeviceLocal,
    /// Transfer crosses cores on the same physical TPU die/package (`is_chip_local && !is_device_local`).
    #[display("chip_local")]
    ChipLocal,
    /// Transfer crosses physical chips over ICI or DCN (`!is_chip_local && !is_device_local`).
    #[display("cross_chip_remote")]
    CrossChipRemote,
}

impl DmaLocalityScope {
    /// Classifies `(is_chip_local, is_device_local)` flags from `DmaLocalityAnnotationProto`.
    ///
    /// # Arguments
    ///
    /// * `is_chip_local` - `DmaLocalityAnnotationProto.is_chip_local`.
    /// * `is_device_local` - `DmaLocalityAnnotationProto.is_device_local`.
    #[must_use]
    pub const fn from_proto_flags(is_chip_local: bool, is_device_local: bool) -> Self {
        if is_device_local {
            Self::DeviceLocal
        } else if is_chip_local {
            Self::ChipLocal
        } else {
            Self::CrossChipRemote
        }
    }

    /// Projects this [`DmaLocalityScope`] back to `(is_chip_local, is_device_local)` flags.
    #[must_use]
    pub const fn to_proto_flags(self) -> (bool, bool) {
        match self {
            Self::DeviceLocal => (true, true),
            Self::ChipLocal => (true, false),
            Self::CrossChipRemote => (false, false),
        }
    }
}

/// Strongly-typed `0.0.55` `stepwatch.proto` `WatchedMetric.attributed_cause` discriminant (`StepwatchAttributedCause`).
#[repr(i32)]
#[derive(
    Debug,
    Clone,
    Copy,
    PartialEq,
    Eq,
    PartialOrd,
    Ord,
    Hash,
    Display,
    IntoPrimitive,
    TryFromPrimitive,
)]
pub enum StepwatchAttributedCause {
    /// Unattributed or unknown stall cause (`0`).
    #[display("CAUSE_UNSPECIFIED")]
    Unspecified = 0,
    /// Host compute / launch bottleneck (`MXLA_HOST_COMPUTE = 1`).
    #[display("MXLA_HOST_COMPUTE")]
    MxlaHostCompute = 1,
    /// Device-to-host DMA stall (`MXLA_D2H_DMA = 2`).
    #[display("MXLA_D2H_DMA")]
    MxlaD2hDma = 2,
    /// Host-to-device DMA stall (`MXLA_H2D_DMA = 3`).
    #[display("MXLA_H2D_DMA")]
    MxlaH2dDma = 3,
    /// Outbound DCN network transmit stall (`MXLA_DCN_TX = 4`).
    #[display("MXLA_DCN_TX")]
    MxlaDcnTx = 4,
    /// Inbound DCN network receive stall (`MXLA_DCN_RX = 5`).
    #[display("MXLA_DCN_RX")]
    MxlaDcnRx = 5,
}

impl StepwatchAttributedCause {
    /// Parses a `stepwatch_config.textproto` enum token (`"MXLA_HOST_COMPUTE"`, etc.).
    ///
    /// # Arguments
    ///
    /// * `token` - Textproto enum identifier token.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::StepwatchConfigError`] if `token` is not a recognized `Stepwatch` cause.
    pub fn from_textproto_token(token: &str) -> LibTpuResult<Self> {
        match token.trim() {
            "CAUSE_UNSPECIFIED" | "UNSPECIFIED" => Ok(Self::Unspecified),
            "MXLA_HOST_COMPUTE" => Ok(Self::MxlaHostCompute),
            "MXLA_D2H_DMA" => Ok(Self::MxlaD2hDma),
            "MXLA_H2H_DMA" | "MXLA_H2D_DMA" => Ok(Self::MxlaH2dDma),
            "MXLA_DCN_TX" => Ok(Self::MxlaDcnTx),
            "MXLA_DCN_RX" => Ok(Self::MxlaDcnRx),
            other => Err(LibTpuError::StepwatchConfigError {
                field: "attributed_cause",
                reason: format!("unrecognized StepWatch attributed_cause '{other}'"),
            }),
        }
    }
}

/// Strongly-typed `0.0.55` `TpuPlatformConfig` compute-node and 3D host-grid descriptor (`TpuPlatformHostDimensions`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Display)]
#[display(
    "nodes={num_compute_nodes},hosts={}x{}x{}",
    host_bounds[0],
    host_bounds[1],
    host_bounds[2]
)]
pub struct TpuPlatformHostDimensions {
    /// Total compute host nodes in the platform configuration (`TpuPlatformConfig.num_compute_nodes`, tag `5`).
    pub num_compute_nodes: u32,
    /// 3D host grid bounds `[x, y, z]` (`TpuPlatformConfig.host_dimensions`, tag `6`).
    pub host_bounds: [u32; 3],
}

impl TpuPlatformHostDimensions {
    /// Constructs and validates a [`TpuPlatformHostDimensions`] descriptor.
    ///
    /// # Arguments
    ///
    /// * `host_bounds` - Positive `[hx, hy, hz]` host grid bounds.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::InvalidArgument`] if any host dimension is zero or overflows `u32`.
    pub fn from_host_bounds(host_bounds: [u32; 3]) -> LibTpuResult<Self> {
        let [hx, hy, hz] = host_bounds;
        if hx == 0 || hy == 0 || hz == 0 {
            return Err(LibTpuError::InvalidArgument {
                parameter: "host_dimensions",
                reason: format!("host_dimensions must be non-zero, got {host_bounds:?}"),
            });
        }
        let num_compute_nodes = hx.checked_mul(hy).and_then(|xy| xy.checked_mul(hz)).ok_or(
            LibTpuError::NumericOverflow {
                context: "TpuPlatformHostDimensions::num_compute_nodes",
            },
        )?;
        Ok(Self {
            num_compute_nodes,
            host_bounds,
        })
    }
}

/// Validated `0.0.55` strided host-to-device gather plan corresponding `1:1` to `xla.StridedGatherProto`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StridedGatherSpec {
    /// Contiguous element byte size (`StridedGatherProto.element_size`).
    pub element_size: NonZeroUsize,
    /// Iteration extent along each logical axis (`StridedGatherProto.counts`).
    pub counts: SmallVec<[usize; 6]>,
    /// Starting byte offset into the source host slice (`StridedGatherProto.src_byte_offset`).
    pub src_byte_offset: usize,
    /// Minimum required accessible byte span in the source host slice (`StridedGatherProto.src_byte_size`).
    pub src_byte_size: usize,
    /// Signed byte stride per logical axis (`StridedGatherProto.src_byte_strides`).
    pub src_byte_strides: SmallVec<[isize; 6]>,
}

impl StridedGatherSpec {
    /// Validates raw `StridedGatherProto` fields against `host_buffer_len` and returns a checked [`StridedGatherSpec`].
    ///
    /// # Arguments
    ///
    /// * `element_size` - Element byte size (`> 0`).
    /// * `counts` - Per-axis element counts (`>= 0`).
    /// * `src_byte_offset` - Starting byte offset into the host slice (`>= 0`).
    /// * `src_byte_size` - Declared total accessible byte span (`>= 0`).
    /// * `src_byte_strides` - Per-axis signed byte strides (matching `counts.len()`).
    /// * `host_buffer_len` - Actual byte length of the source host buffer slice.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::StridedGatherPlanInvalid`] if `element_size == 0`, `counts.len() != src_byte_strides.len()`,
    /// any count or `src_byte_offset`/`src_byte_size` is negative, or any reachable element span falls outside `0..host_buffer_len`.
    #[allow(clippy::too_many_lines)]
    pub fn validate_raw(
        element_size: u64,
        counts: &[i64],
        src_byte_offset: i64,
        src_byte_size: i64,
        src_byte_strides: &[i64],
        host_buffer_len: usize,
    ) -> LibTpuResult<Self> {
        let fail = |reason: String| -> LibTpuError {
            LibTpuError::strided_gather_plan_invalid(
                element_size,
                src_byte_offset,
                src_byte_size,
                counts.to_vec(),
                src_byte_strides.to_vec(),
                host_buffer_len,
                reason,
            )
        };

        let elem_usize = usize::try_from(element_size)
            .ok()
            .and_then(NonZeroUsize::new)
            .ok_or_else(|| fail(String::from("element_size must be a positive usize")))?;
        if counts.len() != src_byte_strides.len() {
            return Err(fail(format!(
                "counts rank ({}) != src_byte_strides rank ({})",
                counts.len(),
                src_byte_strides.len()
            )));
        }
        let base_off = usize::try_from(src_byte_offset)
            .map_err(|_| fail(String::from("src_byte_offset must be non-negative")))?;
        let declared_span = usize::try_from(src_byte_size)
            .map_err(|_| fail(String::from("src_byte_size must be non-negative")))?;
        if declared_span > host_buffer_len {
            return Err(fail(format!(
                "declared src_byte_size ({declared_span}) exceeds host_buffer_len ({host_buffer_len})"
            )));
        }

        let mut checked_counts: SmallVec<[usize; 6]> = SmallVec::with_capacity(counts.len());
        let mut checked_strides: SmallVec<[isize; 6]> = SmallVec::with_capacity(counts.len());
        let mut has_zero_extent = false;
        let mut min_delta: i64 = 0;
        let mut max_delta: i64 = 0;

        for (&c_raw, &s_raw) in counts.iter().zip(src_byte_strides.iter()) {
            let c_usize = usize::try_from(c_raw)
                .map_err(|_| fail(format!("negative dimension count {c_raw}")))?;
            if c_usize == 0 {
                has_zero_extent = true;
            } else if c_raw > 1 {
                let span = (c_raw - 1)
                    .checked_mul(s_raw)
                    .ok_or_else(|| fail(String::from("stride * (count - 1) overflow")))?;
                if span < 0 {
                    min_delta = min_delta.checked_add(span).ok_or_else(|| {
                        fail(String::from("negative stride accumulation underflow"))
                    })?;
                } else {
                    max_delta = max_delta.checked_add(span).ok_or_else(|| {
                        fail(String::from("positive stride accumulation overflow"))
                    })?;
                }
            }
            checked_counts.push(c_usize);
            #[allow(clippy::cast_possible_truncation)]
            checked_strides.push(s_raw as isize);
        }

        let effective_limit = if declared_span == 0 {
            host_buffer_len
        } else {
            declared_span
        };
        if !has_zero_extent {
            let min_addr = i128::from(src_byte_offset) + i128::from(min_delta);
            if min_addr < 0 {
                return Err(fail(format!(
                    "negative reachable gather address ({min_addr}) from base {base_off}"
                )));
            }
            let max_end_i128 = i128::from(src_byte_offset)
                + i128::from(max_delta)
                + i128::try_from(elem_usize.get()).unwrap_or(i128::MAX);
            if max_end_i128 > i128::try_from(effective_limit).unwrap_or(0) {
                return Err(fail(format!(
                    "reachable gather end ({max_end_i128}) exceeds limit ({effective_limit})"
                )));
            }
        }

        Ok(Self {
            element_size: elem_usize,
            counts: checked_counts,
            src_byte_offset: base_off,
            src_byte_size: effective_limit,
            src_byte_strides: checked_strides,
        })
    }

    /// Computes the total contiguous destination byte length (`product(counts) * element_size`).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::NumericOverflow`] if the element product overflows `usize`.
    pub fn destination_byte_len(&self) -> LibTpuResult<usize> {
        let mut total_elems: usize = 1;
        for &c in &self.counts {
            total_elems = total_elems
                .checked_mul(c)
                .ok_or(LibTpuError::NumericOverflow {
                    context: "StridedGatherSpec::destination_byte_len",
                })?;
        }
        total_elems
            .checked_mul(self.element_size.get())
            .ok_or(LibTpuError::NumericOverflow {
                context: "StridedGatherSpec::destination_byte_len",
            })
    }

    /// Gathers strided elements from `host_src` into a densely packed major-to-minor `Vec<u8>`.
    ///
    /// # Arguments
    ///
    /// * `host_src` - Source host byte slice validated against `self.src_byte_size`.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::StridedGatherPlanInvalid`] or [`LibTpuError::NumericOverflow`] if
    /// `host_src` is shorter than `self.src_byte_size` or any computed element slice is out of bounds.
    pub fn gather_into_contiguous(&self, host_src: &[u8]) -> LibTpuResult<Vec<u8>> {
        if host_src.len() < self.src_byte_size {
            return Err(LibTpuError::strided_gather_plan_invalid(
                self.element_size.get() as u64,
                i64::try_from(self.src_byte_offset).unwrap_or(i64::MAX),
                i64::try_from(self.src_byte_size).unwrap_or(i64::MAX),
                self.counts
                    .iter()
                    .map(|&c| i64::try_from(c).unwrap_or(i64::MAX))
                    .collect(),
                self.src_byte_strides.iter().map(|&s| s as i64).collect(),
                host_src.len(),
                String::from("host_src shorter than validated src_byte_size"),
            ));
        }
        let dst_bytes = self.destination_byte_len()?;
        if dst_bytes == 0 {
            return Ok(Vec::new());
        }
        let elem_len = self.element_size.get();
        let rank = self.counts.len();
        let total_elems = dst_bytes / elem_len;
        let mut out = Vec::with_capacity(dst_bytes);
        let mut coords: SmallVec<[usize; 6]> = SmallVec::from_elem(0, rank);
        let base_i128 = i128::try_from(self.src_byte_offset).unwrap_or(0);
        let elem_i128 = i128::try_from(elem_len).unwrap_or(0);

        for _ in 0..total_elems {
            let mut addr = base_i128;
            for (&coord, &stride) in coords.iter().zip(self.src_byte_strides.iter()) {
                addr += i128::try_from(coord).unwrap_or(0) * i128::try_from(stride).unwrap_or(0);
            }
            let slice = usize::try_from(addr)
                .ok()
                .and_then(|start| {
                    usize::try_from(addr + elem_i128)
                        .ok()
                        .and_then(|end| host_src.get(start..end))
                })
                .ok_or(LibTpuError::NumericOverflow {
                    context: "StridedGatherSpec::slice_bounds",
                })?;
            out.extend_from_slice(slice);

            for (coord_slot, &dim_len) in coords.iter_mut().zip(self.counts.iter()).rev() {
                *coord_slot += 1;
                if *coord_slot < dim_len {
                    break;
                }
                *coord_slot = 0;
            }
        }
        Ok(out)
    }
}

#[cfg(test)]
#[allow(clippy::indexing_slicing)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    //! Unit tests for `0.0.55` domain newtypes, enums, and checked [`StridedGatherSpec`] plans (`100%` branch coverage).

    use super::*;

    /// Verifies [`TpuRuntimeBaseAbiVersion`], [`DeepSeaCompilerHash`], and [`MosaicDialectVersion`].
    #[test]
    fn test_v055_abi_hash_and_mosaic_versions() -> LibTpuResult<()> {
        assert_eq!(
            TpuRuntimeBaseAbiVersion::CURRENT,
            TpuRuntimeBaseAbiVersion::V168
        );
        assert_eq!(
            TpuRuntimeBaseAbiVersion::V168.to_string(),
            "tpu_runtime_abi_v168"
        );
        assert_eq!(i64::from(TpuRuntimeBaseAbiVersion::from(168_i64)), 168);
        assert!(TpuRuntimeBaseAbiVersion::V166.is_backward_compatible());
        assert!(TpuRuntimeBaseAbiVersion::V167.is_backward_compatible());
        assert!(TpuRuntimeBaseAbiVersion::V168.is_backward_compatible());
        assert!(!TpuRuntimeBaseAbiVersion(165).is_backward_compatible());
        assert!(!TpuRuntimeBaseAbiVersion(169).is_backward_compatible());

        let h55 = DeepSeaCompilerHash::parse(DeepSeaCompilerHash::V0_0_55_HEX)?;
        let h54 = DeepSeaCompilerHash::parse(DeepSeaCompilerHash::V0_0_54_HEX)?;
        let h53 = DeepSeaCompilerHash::parse(DeepSeaCompilerHash::V0_0_53_HEX)?;
        let h_other = DeepSeaCompilerHash::parse(
            "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef",
        )?;
        assert_eq!(h55.as_str(), DeepSeaCompilerHash::V0_0_55_HEX);
        assert_eq!(h55.to_string(), DeepSeaCompilerHash::V0_0_55_HEX);
        assert!(h55.is_known_compatible());
        assert!(h54.is_known_compatible());
        assert!(h53.is_known_compatible());
        assert!(!h_other.is_known_compatible());
        assert!(DeepSeaCompilerHash::parse("short").is_err());
        assert!(
            DeepSeaCompilerHash::parse(
                "E3FEDAE1B04F1445CADC8008BB463434FE254EA86DD467C0B06C3E4E06256B92"
            )
            .is_err()
        );
        assert!(
            DeepSeaCompilerHash::parse(
                "g3fedae1b04f1445cadc8008bb463434fe254ea86dd467c0b06c3e4e06256b92"
            )
            .is_err()
        );

        assert_eq!(
            MosaicDialectVersion(23).validate("tpu")?,
            MosaicDialectVersion(23)
        );
        assert_eq!(
            MosaicDialectVersion::MAX_SUPPORTED_0_0_55.validate("tpu")?,
            MosaicDialectVersion(24)
        );
        assert_eq!(MosaicDialectVersion(23).to_string(), "mosaic_v23");
        assert!(MosaicDialectVersion(0).validate("tpu").is_err());
        assert!(
            MosaicDialectVersion(25)
                .validate("mosaic_custom_call")
                .is_err()
        );
        Ok(())
    }

    /// Verifies [`LinkerFixupKind`], [`DmaLocalityScope`], [`StepwatchAttributedCause`], and [`TpuPlatformHostDimensions`].
    #[test]
    fn test_v055_enums_and_host_dimensions() -> LibTpuResult<()> {
        for (raw, expected, label) in [
            (0_i32, LinkerFixupKind::NoRewrite, "NO_REWRITE"),
            (1, LinkerFixupKind::HloString, "HLO_STRING"),
            (
                2,
                LinkerFixupKind::HloInstructionProto,
                "HLO_INSTRUCTION_PROTO",
            ),
            (3, LinkerFixupKind::HloModuleId, "HLO_MODULE_ID"),
        ] {
            let k = LinkerFixupKind::try_from(raw)
                .map_err(|_| LibTpuError::NumericOverflow { context: "fixup" })?;
            assert_eq!(k, expected);
            assert_eq!(i32::from(k), raw);
            assert_eq!(k.to_string(), label);
        }
        assert!(LinkerFixupKind::try_from(99_i32).is_err());

        for (flags, expected, canonical_flags, text) in [
            (
                (true, true),
                DmaLocalityScope::DeviceLocal,
                (true, true),
                "device_local",
            ),
            (
                (false, true),
                DmaLocalityScope::DeviceLocal,
                (true, true),
                "device_local",
            ),
            (
                (true, false),
                DmaLocalityScope::ChipLocal,
                (true, false),
                "chip_local",
            ),
            (
                (false, false),
                DmaLocalityScope::CrossChipRemote,
                (false, false),
                "cross_chip_remote",
            ),
        ] {
            let scope = DmaLocalityScope::from_proto_flags(flags.0, flags.1);
            assert_eq!(scope, expected);
            assert_eq!(scope.to_proto_flags(), canonical_flags);
            assert_eq!(scope.to_string(), text);
        }

        for (tok, expected) in [
            ("CAUSE_UNSPECIFIED", StepwatchAttributedCause::Unspecified),
            ("UNSPECIFIED", StepwatchAttributedCause::Unspecified),
            (
                "MXLA_HOST_COMPUTE",
                StepwatchAttributedCause::MxlaHostCompute,
            ),
            ("MXLA_D2H_DMA", StepwatchAttributedCause::MxlaD2hDma),
            ("MXLA_H2D_DMA", StepwatchAttributedCause::MxlaH2dDma),
            ("MXLA_H2H_DMA", StepwatchAttributedCause::MxlaH2dDma),
            ("MXLA_DCN_TX", StepwatchAttributedCause::MxlaDcnTx),
            ("MXLA_DCN_RX", StepwatchAttributedCause::MxlaDcnRx),
        ] {
            let parsed = StepwatchAttributedCause::from_textproto_token(tok)?;
            assert_eq!(parsed, expected);
            assert_ne!(parsed.to_string(), "");
            assert_eq!(
                StepwatchAttributedCause::try_from(i32::from(parsed)).ok(),
                Some(parsed)
            );
        }
        assert!(StepwatchAttributedCause::from_textproto_token("BOGUS_CAUSE").is_err());

        let dims = TpuPlatformHostDimensions::from_host_bounds([2, 2, 4])?;
        assert_eq!(dims.num_compute_nodes, 16);
        assert_eq!(dims.to_string(), "nodes=16,hosts=2x2x4");
        assert!(TpuPlatformHostDimensions::from_host_bounds([0, 2, 1]).is_err());
        assert!(TpuPlatformHostDimensions::from_host_bounds([2, 0, 1]).is_err());
        assert!(TpuPlatformHostDimensions::from_host_bounds([2, 2, 0]).is_err());
        assert!(TpuPlatformHostDimensions::from_host_bounds([u32::MAX, 2, 2]).is_err());
        Ok(())
    }

    /// Verifies positive, negative, zero-extent, scalar, and error branches of [`StridedGatherSpec`].
    #[test]
    fn test_strided_gather_spec_validation_and_execution() -> LibTpuResult<()> {
        // 2x3 matrix of u16 transposed/reversed via positive + negative strides
        let src: Vec<u8> = (0_u8..16).collect();
        // Start at byte 4, counts=[2, 3], strides=[6, -2], elem=2:
        // (0,0)->4..6, (0,1)->2..4, (0,2)->0..2
        // (1,0)->10..12, (1,1)->8..10, (1,2)->6..8
        let spec = StridedGatherSpec::validate_raw(2, &[2, 3], 4, 12, &[6, -2], src.len())?;
        assert_eq!(spec.destination_byte_len()?, 12);
        let gathered = spec.gather_into_contiguous(&src)?;
        assert_eq!(gathered, vec![4, 5, 2, 3, 0, 1, 10, 11, 8, 9, 6, 7]);
        assert!(spec.gather_into_contiguous(&src[..4]).is_err());

        // Scalar (rank-0) with src_byte_size == 0 fallback to host_buffer_len
        let scalar_spec = StridedGatherSpec::validate_raw(4, &[], 4, 0, &[], src.len())?;
        assert_eq!(scalar_spec.gather_into_contiguous(&src)?, vec![4, 5, 6, 7]);

        // Zero-extent dimension
        let zero_spec = StridedGatherSpec::validate_raw(4, &[2, 0], 0, 0, &[8, 4], 0)?;
        assert_eq!(zero_spec.destination_byte_len()?, 0);
        assert_eq!(zero_spec.gather_into_contiguous(&[])?, Vec::<u8>::new());

        // Unit-extent dimension (c_usize == 1)
        let unit_spec = StridedGatherSpec::validate_raw(2, &[1, 2], 0, 4, &[999, 2], 4)?;
        assert_eq!(
            unit_spec.gather_into_contiguous(&src[..4])?,
            vec![0, 1, 2, 3]
        );

        // Error branches: zero elem, rank mismatch, negative offset/size, declared_span > host,
        // negative count, negative reachable addr, max_end > limit, stride mul overflow, dest overflow
        assert!(StridedGatherSpec::validate_raw(0, &[1], 0, 4, &[4], 4).is_err());
        assert!(StridedGatherSpec::validate_raw(4, &[1, 2], 0, 8, &[4], 8).is_err());
        assert!(StridedGatherSpec::validate_raw(4, &[1], -4, 4, &[4], 8).is_err());
        assert!(StridedGatherSpec::validate_raw(4, &[1], 0, -1, &[4], 8).is_err());
        assert!(StridedGatherSpec::validate_raw(4, &[1], 0, 32, &[4], 8).is_err());
        assert!(StridedGatherSpec::validate_raw(4, &[-1], 0, 8, &[4], 8).is_err());
        assert!(StridedGatherSpec::validate_raw(2, &[3], 2, 8, &[-2], 8).is_err());
        assert!(StridedGatherSpec::validate_raw(4, &[3], 0, 8, &[4], 8).is_err());
        assert!(StridedGatherSpec::validate_raw(1, &[3], 0, 0, &[i64::MAX], 8).is_err());
        assert!(
            StridedGatherSpec::validate_raw(1, &[2, 2], 0, 0, &[i64::MAX, i64::MAX], 8).is_err()
        );
        assert!(
            StridedGatherSpec::validate_raw(1, &[2, 2], 0, 0, &[-i64::MAX, -i64::MAX], 8).is_err()
        );

        let huge_zero = StridedGatherSpec {
            element_size: NonZeroUsize::MAX,
            counts: SmallVec::from_slice(&[usize::MAX, 2]),
            src_byte_offset: 0,
            src_byte_size: 0,
            src_byte_strides: SmallVec::from_slice(&[0, 0]),
        };
        assert!(huge_zero.destination_byte_len().is_err());
        assert!(huge_zero.gather_into_contiguous(&[]).is_err());
        let oob_spec = StridedGatherSpec {
            element_size: NonZeroUsize::MIN,
            counts: SmallVec::from_slice(&[1]),
            src_byte_offset: 8,
            src_byte_size: 0,
            src_byte_strides: SmallVec::from_slice(&[1]),
        };
        assert!(oob_spec.gather_into_contiguous(&[0_u8; 2]).is_err());
        let huge_elem = StridedGatherSpec {
            element_size: NonZeroUsize::MAX,
            counts: SmallVec::from_slice(&[2]),
            src_byte_offset: 0,
            src_byte_size: 0,
            src_byte_strides: SmallVec::from_slice(&[0]),
        };
        assert!(huge_elem.destination_byte_len().is_err());
        Ok(())
    }
}
