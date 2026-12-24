//! Memory space colors, scalar ALU/coordination opcodes, precision/fusion modes, and debug events.

use crate::error::{LibTpuError, LibTpuResult};
use crate::types::element::ElementType;
use derive_more::{Add, Display, From, Into, Sub};

/// XLA `MemorySpaceAssignment` memory space color (`MemorySpaceColor`).
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Display)]
pub enum MemorySpaceColor {
    /// Default High-Bandwidth Memory (`HBM`, color `0`).
    #[default]
    #[display("HBM")]
    Hbm = 0,
    /// Alternate on-chip Vector Memory (`VMEM`, color `1`).
    #[display("VMEM")]
    Vmem = 1,
    /// On-chip Scalar Memory (`SMEM`, color `2`).
    #[display("SMEM")]
    Smem = 2,
    /// On-chip Collective Memory (`CMEM`, color `3`).
    #[display("CMEM")]
    Cmem = 3,
    /// Pinned host memory for host-offloading (`HOST_PINNED`, color `4`).
    #[display("HOST_PINNED")]
    HostPinned = 4,
}

impl MemorySpaceColor {
    /// Converts a raw 8-bit memory space color into [`MemorySpaceColor`].
    ///
    /// # Arguments
    ///
    /// * `raw` - Raw memory space color (`0..=4`).
    #[must_use]
    pub const fn from_raw(raw: u8) -> Self {
        match raw {
            0 => Self::Hbm,
            1 => Self::Vmem,
            2 => Self::Smem,
            3 => Self::Cmem,
            _ => Self::HostPinned,
        }
    }

    /// Returns the raw 8-bit color index of this [`MemorySpaceColor`].
    #[must_use]
    pub const fn as_raw(self) -> u8 {
        self as u8
    }
}

/// `TensorCore` Scalar ALU (`S0` / `S1`) instruction opcode (`ScalarAluOpcode`).
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Display)]
pub enum ScalarAluOpcode {
    /// Scalar no-op (`0`).
    #[default]
    #[display("s.nop")]
    Noop = 0,
    /// Move 32-bit immediate into scalar register (`1`).
    #[display("s.mov_imm")]
    MovImm = 1,
    /// 64-bit unsigned integer addition (`2`).
    #[display("s.add_u64")]
    AddU64 = 2,
    /// 64-bit unsigned integer subtraction (`3`).
    #[display("s.sub_u64")]
    SubU64 = 3,
    /// 64-bit unsigned integer multiplication (`4`).
    #[display("s.mul_u64")]
    MulU64 = 4,
    /// Unsigned less-than comparison setting predicate register (`5`).
    #[display("s.cmp_lt")]
    CmpLt = 5,
    /// PC-relative conditional branch on predicate register (`6`).
    #[display("s.branch_cond")]
    BranchCond = 6,
    /// Program halt (`7`).
    #[display("s.halt")]
    Halt = 7,
    /// Wait on hardware `SyncFlag` threshold (`8`).
    #[display("s.wait_sync_flag")]
    WaitSyncFlag = 8,
    /// Fused scalar iota/concatenate address arithmetic (`9`).
    #[display("s.add_iota_concat")]
    AddIotaConcat = 9,
}

impl ScalarAluOpcode {
    /// Converts a raw 8-bit scalar ALU opcode into [`ScalarAluOpcode`].
    ///
    /// # Arguments
    ///
    /// * `raw` - Raw scalar ALU opcode (`0..=9`).
    #[must_use]
    pub const fn from_raw(raw: u8) -> Self {
        match raw {
            0 => Self::Noop,
            1 => Self::MovImm,
            2 => Self::AddU64,
            3 => Self::SubU64,
            4 => Self::MulU64,
            5 => Self::CmpLt,
            6 => Self::BranchCond,
            7 => Self::Halt,
            8 => Self::WaitSyncFlag,
            _ => Self::AddIotaConcat,
        }
    }

    /// Returns the raw 8-bit discriminant of this [`ScalarAluOpcode`].
    #[must_use]
    pub const fn as_raw(self) -> u8 {
        self as u8
    }
}

/// Distributed `tensorflow.CoordinationService` RPC method identifier (`CoordinationOpcode`).
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Display)]
pub enum CoordinationOpcode {
    /// `RegisterTask` (`1`).
    #[default]
    #[display("RegisterTask")]
    RegisterTask = 1,
    /// `Heartbeat` (`2`).
    #[display("Heartbeat")]
    Heartbeat = 2,
    /// `WaitForAllTasks` (`3`).
    #[display("WaitForAllTasks")]
    WaitForAllTasks = 3,
    /// `ShutdownTask` (`4`).
    #[display("ShutdownTask")]
    ShutdownTask = 4,
    /// `ResetTask` (`5`).
    #[display("ResetTask")]
    ResetTask = 5,
    /// `ReportErrorToTask` (`6`).
    #[display("ReportErrorToTask")]
    ReportErrorToTask = 6,
    /// `ReportErrorToService` (`7`).
    #[display("ReportErrorToService")]
    ReportErrorToService = 7,
    /// `GetTaskState` (`8`).
    #[display("GetTaskState")]
    GetTaskState = 8,
    /// `InsertKeyValue` (`9`).
    #[display("InsertKeyValue")]
    InsertKeyValue = 9,
    /// `GetKeyValue` (`10`).
    #[display("GetKeyValue")]
    GetKeyValue = 10,
    /// `TryGetKeyValue` (`11`).
    #[display("TryGetKeyValue")]
    TryGetKeyValue = 11,
    /// `GetKeyValueDir` (`12`).
    #[display("GetKeyValueDir")]
    GetKeyValueDir = 12,
    /// `IncrementKeyValue` (`13`).
    #[display("IncrementKeyValue")]
    IncrementKeyValue = 13,
    /// `DeleteKeyValue` (`14`).
    #[display("DeleteKeyValue")]
    DeleteKeyValue = 14,
    /// `Barrier` (`15`).
    #[display("Barrier")]
    Barrier = 15,
    /// `CancelBarrier` (`16`).
    #[display("CancelBarrier")]
    CancelBarrier = 16,
    /// `GetAliveTasks` (`17`).
    #[display("GetAliveTasks")]
    GetAliveTasks = 17,
    /// `PollForError` (`18`).
    #[display("PollForError")]
    PollForError = 18,
}

/// Type alias for [`CoordinationOpcode`] (`CoordinationMethodId`).
pub type CoordinationMethodId = CoordinationOpcode;

/// Floating-point contraction rounding and accumulation mode (`PrecisionMode`) mapped 1:1 from `OpenXLA` `xla::PrecisionConfig::Precision` (`0..=2`) and
///
/// `#stablehlo<precision ...>` attributes.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Display)]
pub enum PrecisionMode {
    /// `OpenXLA` `DEFAULT` (`0`): rounds `F32` inputs to IEEE-754 round-to-nearest-even `BF16`
    /// prior to `F32` systolic accumulation (exact Cloud TPU MXU default hardware behavior).
    #[default]
    #[display("DEFAULT")]
    DefaultBf16 = 0,
    /// `OpenXLA` `HIGH` (`1`): decomposes `F32` operands into `hi_bf16 + lo_bf16` (`3`-pass / `6`-pass
    /// BF16 systolic FMA algorithm) with `F32` accumulation.
    #[display("HIGH")]
    HighBf16ThreePass = 1,
    /// `OpenXLA` `HIGHEST` (`2`): full IEEE-754 `F32` FMA accumulation (`jax.lax.Precision.HIGHEST`).
    #[display("HIGHEST")]
    HighestF32 = 2,
    /// Full IEEE-754 `F64` double-precision contraction (`ExactF64`).
    #[display("EXACT_F64")]
    ExactF64 = 3,
}

impl PrecisionMode {
    /// Maps an `OpenXLA` `xla::PrecisionConfig::Precision` protobuf integer (`0` = `DEFAULT`,
    /// `1` = `HIGH`, `2` = `HIGHEST`) and operand [`ElementType`] to a [`PrecisionMode`].
    ///
    /// # Arguments
    ///
    /// * `raw` - Raw `xla::PrecisionConfig::Precision` discriminant (`0..=2`).
    /// * `elem_type` - Operand [`ElementType`] (`F64` promotes to [`Self::ExactF64`]).
    #[must_use]
    pub const fn from_xla_precision_proto(raw: i32, elem_type: ElementType) -> Self {
        if matches!(elem_type, ElementType::F64 | ElementType::C128) {
            return Self::ExactF64;
        }
        match raw {
            0 => Self::DefaultBf16,
            1 => Self::HighBf16ThreePass,
            _ => Self::HighestF32,
        }
    }

    /// Parses a textual `StableHLO` `#stablehlo<precision ...>` attribute token into [`PrecisionMode`].
    ///
    /// # Arguments
    ///
    /// * `token` - Case-insensitive precision token (`"DEFAULT"`, `"HIGH"`, `"HIGHEST"`, `"EXACT_F64"`).
    /// * `elem_type` - Operand [`ElementType`] (`F64` promotes to [`Self::ExactF64`]).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::InvalidArgument`] if `token` is not a recognized precision level.
    pub fn from_stablehlo_attr(token: &str, elem_type: ElementType) -> LibTpuResult<Self> {
        if matches!(elem_type, ElementType::F64 | ElementType::C128) {
            return Ok(Self::ExactF64);
        }
        match token.trim().to_ascii_uppercase().as_str() {
            "DEFAULT" => Ok(Self::DefaultBf16),
            "HIGH" => Ok(Self::HighBf16ThreePass),
            "HIGHEST" => Ok(Self::HighestF32),
            "EXACT_F64" | "F64" => Ok(Self::ExactF64),
            other => Err(LibTpuError::InvalidArgument {
                parameter: "precision_config",
                reason: format!("unrecognized StableHLO precision token '{other}'"),
            }),
        }
    }

    /// Returns the raw 8-bit discriminant of this [`PrecisionMode`].
    #[must_use]
    pub const fn as_raw(self) -> u8 {
        self as u8
    }

    /// Resolves an `OpenXLA` `PrecisionConfig` protobuf (`operand_precision` list and `algorithm`
    /// enum) and operand [`ElementType`] into a [`PrecisionMode`].
    ///
    /// # Arguments
    ///
    /// * `operand_precision` - Slice of `xla::PrecisionConfig::Precision` discriminants (`0..=2`).
    /// * `algorithm` - Raw `xla::PrecisionConfig::Algorithm` discriminant (`0..=15`).
    /// * `elem_type` - Operand [`ElementType`] (`F64` / `C128` promotes to [`Self::ExactF64`]).
    #[must_use]
    pub fn from_xla_precision_config(
        operand_precision: &[i32],
        algorithm: i32,
        elem_type: ElementType,
    ) -> Self {
        if matches!(elem_type, ElementType::F64 | ElementType::C128) {
            return Self::ExactF64;
        }
        match algorithm {
            5 | 6 => Self::DefaultBf16,
            7..=9 => Self::HighBf16ThreePass,
            10 | 11 | 13 => Self::HighestF32,
            12 => Self::ExactF64,
            _ => {
                let max_prec = operand_precision.iter().copied().max().unwrap_or(0);
                Self::from_xla_precision_proto(max_prec, elem_type)
            }
        }
    }
}

/// Compiler kernel-fusion region classification (`FusionKind`).
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Display)]
pub enum FusionKind {
    /// Elementwise unary/binary/ternary DAG loop fusion (`kLoop`).
    #[default]
    #[display("kLoop")]
    LoopElementwise = 0,
    /// Producer prologue + reduction + epilogue tile fusion (`kInput`).
    #[display("kInput")]
    InputReduction = 1,
    /// `DotGeneral` / `Convolution` contraction + bias/activation epilogue fusion (`kOutput`).
    #[display("kOutput")]
    OutputDotEpilogue = 2,
    /// Counter-based Threefry `2x32` / Philox round-chain + distribution fusion (`kThreefryPrng`).
    #[display("kThreefryPrng")]
    ThreefryPrngRoundChain = 3,
    /// `CHLO` minimax rational / Chebyshev polynomial evaluation fusion (`kChloPolynomial`).
    #[display("kChloPolynomial")]
    ChloChebyshevPolynomial = 4,
    /// Multi-output sibling consumer fusion sharing common producers (`kMultiOutput`).
    #[display("kMultiOutput")]
    MultiOutputSibling = 5,
}

impl FusionKind {
    /// Converts a raw 8-bit fusion discriminant into [`FusionKind`].
    ///
    /// # Arguments
    ///
    /// * `raw` - Raw fusion discriminant (`0..=5`).
    #[must_use]
    pub const fn from_raw(raw: u8) -> Self {
        match raw {
            0 => Self::LoopElementwise,
            1 => Self::InputReduction,
            2 => Self::OutputDotEpilogue,
            3 => Self::ThreefryPrngRoundChain,
            4 => Self::ChloChebyshevPolynomial,
            _ => Self::MultiOutputSibling,
        }
    }

    /// Returns the raw 8-bit discriminant of this [`FusionKind`].
    #[must_use]
    pub const fn as_raw(self) -> u8 {
        self as u8
    }
}

/// Strongly-typed compiler fusion region identifier (`FusionRegionId`).
#[repr(transparent)]
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Display, From, Into, Add, Sub,
)]
#[display("fusion_{_0}")]
pub struct FusionRegionId(pub u32);

impl FusionRegionId {
    /// Checked increment returning the next sequential [`FusionRegionId`].
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::NumericOverflow`] if `self.0 == u32::MAX`.
    pub const fn checked_next(self) -> LibTpuResult<Self> {
        match self.0.checked_add(1) {
            Some(next) => Ok(Self(next)),
            None => Err(LibTpuError::NumericOverflow {
                context: "FusionRegionId",
            }),
        }
    }
}

/// Strongly-typed `0.0.54` `libtpu.sdk.debug` diagnostic callback event classification (`DebugCallbackEventKind`).
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default, Display)]
pub enum DebugCallbackEventKind {
    /// Out-of-bounds memory access check failure (`is_bounds_check_fail`).
    #[default]
    #[display("is_bounds_check_fail")]
    BoundsCheckFail = 0,
    /// ASIC `CoreDump` capture event (`is_core_dump`).
    #[display("is_core_dump")]
    CoreDump = 1,
    /// `FusionDebugCallbackAttributes` kernel fusion trace event (`is_fusion`).
    #[display("is_fusion")]
    Fusion = 2,
    /// Inter-Chip Interconnect silent data corruption mismatch (`is_ici_sdc_mismatch`).
    #[display("is_ici_sdc_mismatch")]
    IciSdcMismatch = 3,
    /// Inter-Chip Interconnect SDC self-test diagnostic log (`is_ici_sdc_test_log`).
    #[display("is_ici_sdc_test_log")]
    IciSdcTestLog = 4,
    /// Inter-Chip Interconnect SDC timeout fault (`is_ici_sdc_timeout`).
    #[display("is_ici_sdc_timeout")]
    IciSdcTimeout = 5,
    /// `0.0.54` dense `MegascaleErrorDigestEvent` slice/network hang digest (`is_megascale_error_digest`).
    #[display("is_megascale_error_digest")]
    MegascaleErrorDigest = 6,
    /// `0.0.54` sparse `MegascaleErrorDigestEvent` worker-culprit digest (`is_megascale_error_digest_sparse`).
    #[display("is_megascale_error_digest_sparse")]
    MegascaleErrorDigestSparse = 7,
    /// `SparseCore` silent data corruption mismatch (`is_sc_mismatch`).
    #[display("is_sc_mismatch")]
    ScMismatch = 8,
    /// `TensorCore` silent data corruption mismatch (`is_sdc_mismatch`).
    #[display("is_sdc_mismatch")]
    SdcMismatch = 9,
    /// `TensorCore` `NaN`/`Inf` silent data corruption alert (`is_sdc_nan_inf`).
    #[display("is_sdc_nan_inf")]
    SdcNanInf = 10,
    /// Hardware `SyncFlag` timeout event (`is_sflag_timeout`).
    #[display("is_sflag_timeout")]
    SflagTimeout = 11,
    /// Sequencer stall `AllCoreStateSummaries` event (`is_tpu_stall`).
    #[display("is_tpu_stall")]
    TpuStall = 12,
    /// Malformed stall artifact diagnostic event (`is_tpu_stall_malformed_artifact`).
    #[display("is_tpu_stall_malformed_artifact")]
    TpuStallMalformedArtifact = 13,
}

impl DebugCallbackEventKind {
    /// Complete ordered list of all 14 `0.0.54` `libtpu.sdk.debug` callback event kinds.
    pub const ALL: [Self; 14] = [
        Self::BoundsCheckFail,
        Self::CoreDump,
        Self::Fusion,
        Self::IciSdcMismatch,
        Self::IciSdcTestLog,
        Self::IciSdcTimeout,
        Self::MegascaleErrorDigest,
        Self::MegascaleErrorDigestSparse,
        Self::ScMismatch,
        Self::SdcMismatch,
        Self::SdcNanInf,
        Self::SflagTimeout,
        Self::TpuStall,
        Self::TpuStallMalformedArtifact,
    ];

    /// Returns the Python `_trigger_debug_callback_for_test` keyword flag name for `self`.
    #[must_use]
    pub const fn flag_name(self) -> &'static str {
        match self {
            Self::BoundsCheckFail => "is_bounds_check_fail",
            Self::CoreDump => "is_core_dump",
            Self::Fusion => "is_fusion",
            Self::IciSdcMismatch => "is_ici_sdc_mismatch",
            Self::IciSdcTestLog => "is_ici_sdc_test_log",
            Self::IciSdcTimeout => "is_ici_sdc_timeout",
            Self::MegascaleErrorDigest => "is_megascale_error_digest",
            Self::MegascaleErrorDigestSparse => "is_megascale_error_digest_sparse",
            Self::ScMismatch => "is_sc_mismatch",
            Self::SdcMismatch => "is_sdc_mismatch",
            Self::SdcNanInf => "is_sdc_nan_inf",
            Self::SflagTimeout => "is_sflag_timeout",
            Self::TpuStall => "is_tpu_stall",
            Self::TpuStallMalformedArtifact => "is_tpu_stall_malformed_artifact",
        }
    }

    /// Parses a `libtpu.sdk.debug._trigger_debug_callback_for_test` keyword flag name into [`Self`].
    ///
    /// # Arguments
    ///
    /// * `flag` - Exact `is_*` keyword flag name.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::InvalidArgument`] if `flag` is not one of the 14 `0.0.54` debug event flags.
    pub fn from_flag_name(flag: &str) -> LibTpuResult<Self> {
        for kind in Self::ALL {
            if kind.flag_name() == flag {
                return Ok(kind);
            }
        }
        Err(LibTpuError::InvalidArgument {
            parameter: "debug_event_flag",
            reason: format!("unrecognized libtpu.sdk.debug event flag '{flag}'"),
        })
    }
}

/// Masking topology applied to fused `FlashAttention` / Scaled Dot-Product Attention score tiles (`AttentionMaskKind`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Display)]
pub enum AttentionMaskKind {
    /// Bidirectional unmasked full attention (`Unmasked`).
    #[default]
    #[display("unmasked")]
    Unmasked,
    /// Autoregressive causal lower-triangular mask (`q_idx >= k_idx`) (`CausalLowerTriangular`).
    #[display("causal_lower_triangular")]
    CausalLowerTriangular,
    /// Local sliding-window causal attention with `window_size` tokens (`SlidingWindow`).
    #[display("sliding_window({window_size})")]
    SlidingWindow {
        /// Maximum backward token distance (`q_idx - k_idx < window_size`).
        window_size: u32,
    },
    /// User-supplied explicit boolean or additive bias mask tensor (`ExplicitBooleanMask`).
    #[display("explicit_boolean_mask")]
    ExplicitBooleanMask,
}

/// Validated Grouped-Query Attention (`GQA`) query-to-KV head ratio (`GqaHeadRatio`, `H_q / H_kv`).
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Display, From, Into)]
#[display("{_0}:1")]
pub struct GqaHeadRatio(pub u16);

impl GqaHeadRatio {
    /// Validates and computes `num_q_heads / num_kv_heads`.
    ///
    /// # Arguments
    ///
    /// * `num_q_heads` - Number of query heads (`>= 1`).
    /// * `num_kv_heads` - Number of key/value heads (`>= 1`, must divide `num_q_heads` evenly).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::FlashAttentionTilingError`] if `num_kv_heads == 0`,
    /// `num_q_heads % num_kv_heads != 0`, or the ratio exceeds `u16::MAX`.
    pub fn new(num_q_heads: usize, num_kv_heads: usize) -> LibTpuResult<Self> {
        if num_kv_heads == 0 || num_q_heads == 0 || (num_q_heads % num_kv_heads) != 0 {
            return Err(LibTpuError::flash_attention_tiling_error(
                String::from("gqa_head_ratio"),
                num_q_heads,
                num_kv_heads,
                0,
                String::from("num_q_heads must be a positive multiple of num_kv_heads"),
            ));
        }
        let ratio = num_q_heads / num_kv_heads;
        let ratio_u16 = u16::try_from(ratio).map_err(|_| {
            LibTpuError::flash_attention_tiling_error(
                String::from("gqa_head_ratio"),
                num_q_heads,
                num_kv_heads,
                0,
                format!("GQA ratio {ratio} exceeds u16::MAX"),
            )
        })?;
        Ok(Self(ratio_u16))
    }

    /// Returns the GQA head ratio widened to `usize`.
    #[must_use]
    pub const fn as_usize(self) -> usize {
        self.0 as usize
    }
}

/// 8-bit floating-point representation classification for `MXU` and SIMD contractions (`Fp8FormatKind`).
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Display)]
pub enum Fp8FormatKind {
    /// `F8E4M3FN` (4 exponent bits, 3 mantissa bits, finite-only, NaN = `0x7F`/`0xFF`).
    #[display("f8e4m3fn")]
    E4M3Fn = 0,
    /// `F8E5M2` (5 exponent bits, 2 mantissa bits, IEEE-like Inf/NaN).
    #[display("f8e5m2")]
    E5M2 = 1,
    /// `F8E4M3FNUZ` (4 exponent bits, 3 mantissa bits, unsigned zero).
    #[display("f8e4m3fnuz")]
    E4M3FnUz = 2,
    /// `F8E5M2FNUZ` (5 exponent bits, 2 mantissa bits, unsigned zero).
    #[display("f8e5m2fnuz")]
    E5M2FnUz = 3,
    /// `F8E4M3B11FNUZ` (bias-11 unsigned-zero TPU/Graphcore FP8 variant).
    #[display("f8e4m3b11fnuz")]
    E4M3B11FnUz = 4,
}

impl Fp8FormatKind {
    /// Classifies an [`ElementType`] into [`Fp8FormatKind`] if it is an 8-bit float format.
    ///
    /// # Arguments
    ///
    /// * `elem_type` - Candidate tensor [`ElementType`].
    #[must_use]
    pub const fn from_element_type(elem_type: ElementType) -> Option<Self> {
        match elem_type {
            ElementType::F8E4M3Fn => Some(Self::E4M3Fn),
            ElementType::F8E5M2 => Some(Self::E5M2),
            ElementType::F8E4M3Fnuz => Some(Self::E4M3FnUz),
            ElementType::F8E5M2Fnuz => Some(Self::E5M2FnUz),
            ElementType::F8E4M3B11Fnuz => Some(Self::E4M3B11FnUz),
            _ => None,
        }
    }

    /// Converts this [`Fp8FormatKind`] back to its canonical [`ElementType`].
    #[must_use]
    pub const fn to_element_type(self) -> ElementType {
        match self {
            Self::E4M3Fn => ElementType::F8E4M3Fn,
            Self::E5M2 => ElementType::F8E5M2,
            Self::E4M3FnUz => ElementType::F8E4M3Fnuz,
            Self::E5M2FnUz => ElementType::F8E5M2Fnuz,
            Self::E4M3B11FnUz => ElementType::F8E4M3B11Fnuz,
        }
    }
}

/// `K`-dimension inner-product reduction tree topology for systolic `MXU` numerical parity (`AccumulationTreeOrder`).
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Display)]
pub enum AccumulationTreeOrder {
    /// Single sequential accumulator across all `K` elements (`LinearSequential`).
    #[display("linear_sequential")]
    LinearSequential = 0,
    /// `128`-deep systolic `MXU` tile sub-accumulators (`v2`–`v5p` `128x128` systolic array) (`SystolicTile128`).
    #[default]
    #[display("systolic_tile_128")]
    SystolicTile128 = 1,
    /// `256`-deep systolic `MXU` tile sub-accumulators (`v6e`/`v7x` `256x256` systolic array) (`SystolicTile256`).
    #[display("systolic_tile_256")]
    SystolicTile256 = 2,
}

impl AccumulationTreeOrder {
    /// Returns the systolic `K`-chunk reduction width (`Some(128)` or `Some(256)`), or `None` for sequential accumulation.
    #[must_use]
    pub const fn tile_width(self) -> Option<usize> {
        match self {
            Self::LinearSequential => None,
            Self::SystolicTile128 => Some(128),
            Self::SystolicTile256 => Some(256),
        }
    }
}

/// Maximum supported Megatron-LM tensor-parallel mesh shard degree (`256`).
pub const MAX_MEGATRON_TP_SHARD_DEGREE: u16 = 256;

/// Validated power-of-two Megatron-LM tensor-parallel shard degree (`MegatronTpShardDegree`, `1..=256`).
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Display, From, Into)]
#[display("tp_{_0}")]
pub struct MegatronTpShardDegree(pub u16);

impl MegatronTpShardDegree {
    /// Validates a power-of-two tensor-parallel shard degree in `1..=MAX_MEGATRON_TP_SHARD_DEGREE`.
    ///
    /// # Arguments
    ///
    /// * `degree` - Tensor-parallel mesh shard degree (`1`, `2`, `4`, `8`, ..., `256`).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::MegatronTpFusionError`] if `degree == 0`, `degree > 256`, or is not a power of two.
    pub fn new(degree: u16) -> LibTpuResult<Self> {
        if degree == 0 || degree > MAX_MEGATRON_TP_SHARD_DEGREE || !degree.is_power_of_two() {
            return Err(LibTpuError::megatron_tp_fusion_error(
                String::from("megatron_tp_shard_degree"),
                degree,
                0,
                0,
                format!("Megatron TP degree {degree} must be a power of two in 1..=256"),
            ));
        }
        Ok(Self(degree))
    }

    /// Returns the shard degree widened to `usize`.
    #[must_use]
    pub const fn as_usize(self) -> usize {
        self.0 as usize
    }
}
