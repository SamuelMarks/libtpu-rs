//! `SwiGLU`, exported C ABI symbol classification, collective overlap, and optimizer enums.

use crate::error::{LibTpuError, LibTpuResult};
use derive_more::{Display, From, Into};

/// Weight layout classification for fused `SwiGLU` (`silu(x @ W_gate) * (x @ W_up)`) FFN projections (`SwiGluGateLayout`).
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Display)]
pub enum SwiGluGateLayout {
    /// Separate `W_gate` and `W_up` contraction operands (`SplitGateUp`).
    #[default]
    #[display("split_gate_up")]
    SplitGateUp = 0,
    /// Pre-concatenated `[W_gate | W_up]` weight matrix along the output feature axis (`ConcatenatedGateUp`).
    #[display("concatenated_gate_up")]
    ConcatenatedGateUp = 1,
}

impl SwiGluGateLayout {
    /// Converts a raw 8-bit discriminant into [`SwiGluGateLayout`].
    ///
    /// # Arguments
    ///
    /// * `raw` - Raw layout discriminant (`0..=1`).
    #[must_use]
    pub const fn from_raw(raw: u8) -> Self {
        match raw {
            0 => Self::SplitGateUp,
            _ => Self::ConcatenatedGateUp,
        }
    }

    /// Returns the raw 8-bit discriminant of this [`SwiGluGateLayout`].
    #[must_use]
    pub const fn as_raw(self) -> u8 {
        self as u8
    }
}

/// Sanctioned dynamic-symbol export namespace category for `libtpu.so` / `libtpu.dylib` / `tpu.dll` (`ExportedSymbolCategory`).
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Display)]
pub enum ExportedSymbolCategory {
    /// Core `OpenXLA` PJRT entrypoint (`GetPjrtApi`).
    #[display("google_pjrt_core")]
    GooglePjrtCore = 0,
    /// Official `LibtpuSdk` & `PyInit_sdk` telemetry entrypoint (`GetLibtpuSdkApi`, `PyInit_sdk`).
    #[display("google_libtpu_sdk")]
    GoogleLibtpuSdk = 1,
    /// Official TensorFlow `NextPluggableDevice` / `TfTpu_*` / `TpuTopology_*` / `TpuEmbedding*` C ABI symbol.
    #[display("google_legacy_tf")]
    GoogleLegacyTf = 2,
    /// Official `TpuDriver_*` C ABI symbol (`TpuDriver_Initialize`, `TpuDriver_Open`, `TpuDriver_Close`).
    #[display("google_tpu_driver")]
    GoogleTpuDriver = 3,
    /// Strongly-typed `libtpu-rs` C11 ergonomic SDK extension (`libtpu_rs_*`).
    #[display("libtpu_rs_c11_extension")]
    LibtpuRsC11Extension = 4,
}

impl ExportedSymbolCategory {
    /// Classifies a dynamic symbol name (stripping an optional Mach-O leading `'_'`) into its
    /// sanctioned [`ExportedSymbolCategory`], or returns `None` if unsanctioned.
    ///
    /// # Arguments
    ///
    /// * `symbol` - Exported dynamic symbol name from `nm` / `objdump` / version script.
    #[must_use]
    pub fn classify_symbol(symbol: &str) -> Option<Self> {
        let normalized = symbol.strip_prefix('_').unwrap_or(symbol);
        if normalized == "GetPjrtApi"
            || normalized.starts_with("PJRT_")
            || normalized.starts_with("pjrt_")
        {
            return Some(Self::GooglePjrtCore);
        }
        if normalized == "GetLibtpuSdkApi"
            || normalized.starts_with("LibtpuSdk_")
            || normalized.starts_with("PyInit_")
        {
            return Some(Self::GoogleLibtpuSdk);
        }
        if normalized.starts_with("TpuDriver_") {
            return Some(Self::GoogleTpuDriver);
        }
        if normalized.starts_with("libtpu_rs_") || normalized.starts_with("libtpu_") {
            return Some(Self::LibtpuRsC11Extension);
        }
        if normalized.starts_with("TfTpu")
            || normalized.starts_with("TF_")
            || normalized.starts_with("TFNPD_")
            || normalized.starts_with("Tpu")
            || normalized.starts_with("PLUGIN_")
            || normalized.contains("DistributedTpu")
            || normalized == "InitializeCreateMeshGlobalState"
            || normalized == "SetGlobalTPUArrayOp_DoWork"
            || normalized == "SparseCore_GetMaxIdsAndUniques"
        {
            return Some(Self::GoogleLegacyTf);
        }
        None
    }
}

/// Pipelining granularity for overlapping `MXU` contractions with Inter-Chip Interconnect (`ICI`) collectives (`ComputeCollectiveOverlapGranularity`).
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Display)]
pub enum ComputeCollectiveOverlapGranularity {
    /// Complete full contraction before launching collective ring (`FullTensorBarrier`).
    #[default]
    #[display("full_tensor_barrier")]
    FullTensorBarrier = 0,
    /// Stream N-panel contraction chunks into software/SPMD ring reduction (`TilePanelPipelined`).
    #[display("tile_panel_pipelined")]
    TilePanelPipelined = 1,
    /// Trigger BAR2 `AsyncDmaSlot` HBM-to-HBM ICI ring chunks per `MXU` panel (`HardwareAsyncDmaRing`).
    #[display("hardware_async_dma_ring")]
    HardwareAsyncDmaRing = 2,
}

impl ComputeCollectiveOverlapGranularity {
    /// Converts a raw 8-bit discriminant into [`ComputeCollectiveOverlapGranularity`].
    ///
    /// # Arguments
    ///
    /// * `raw` - Raw overlap granularity discriminant (`0..=2`).
    #[must_use]
    pub const fn from_raw(raw: u8) -> Self {
        match raw {
            0 => Self::FullTensorBarrier,
            1 => Self::TilePanelPipelined,
            _ => Self::HardwareAsyncDmaRing,
        }
    }

    /// Returns the raw 8-bit discriminant of this [`ComputeCollectiveOverlapGranularity`].
    #[must_use]
    pub const fn as_raw(self) -> u8 {
        self as u8
    }
}

/// Fused in-place multi-tensor parameter update schedule (`FusedOptimizerKind`).
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Display)]
pub enum FusedOptimizerKind {
    /// Stochastic Gradient Descent with optional Nesterov momentum (`SgdMomentum`).
    #[display("sgd_momentum")]
    SgdMomentum = 0,
    /// Diagonal `Adagrad` accumulator update (`Adagrad`).
    #[display("adagrad")]
    Adagrad = 1,
    /// L2-coupled `Adam` moment update (`Adam`).
    #[display("adam")]
    Adam = 2,
    /// Decoupled weight-decay `AdamW` update (`AdamW`).
    #[default]
    #[display("adamw")]
    AdamW = 3,
    /// Sign-momentum `Lion` update (`Lion`).
    #[display("lion")]
    Lion = 4,
    /// Factored second-moment `Adafactor` update (`Adafactor`).
    #[display("adafactor")]
    Adafactor = 5,
}

impl FusedOptimizerKind {
    /// Converts a raw 8-bit discriminant into [`FusedOptimizerKind`].
    ///
    /// # Arguments
    ///
    /// * `raw` - Raw optimizer discriminant (`0..=5`).
    #[must_use]
    pub const fn from_raw(raw: u8) -> Self {
        match raw {
            0 => Self::SgdMomentum,
            1 => Self::Adagrad,
            2 => Self::Adam,
            3 => Self::AdamW,
            4 => Self::Lion,
            _ => Self::Adafactor,
        }
    }

    /// Returns the raw 8-bit discriminant of this [`FusedOptimizerKind`].
    #[must_use]
    pub const fn as_raw(self) -> u8 {
        self as u8
    }
}

/// Fused shared-operand dual/triple backward contraction schedule kind (`DualGemmBackwardKind`).
#[repr(u8)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Display)]
pub enum DualGemmBackwardKind {
    /// Simultaneous `dX = dY @ W^T` and `dW = X^T @ dY` sharing a single L2/VMEM `dY` panel pack (`0`).
    #[default]
    #[display("input_and_weight_grad_shared_dy")]
    InputAndWeightGradSharedDy = 0,
    /// Simultaneous `dW_q`, `dW_k`, and `dW_v` weight gradients sharing packed normalized `NormX` (`1`).
    #[display("qkv_triple_grad_shared_norm_x")]
    QkvTripleGradSharedNormX = 1,
    /// Simultaneous `SwiGLU` `dW_gate` and `dW_up` contractions sharing post-attention `NormX` (`2`).
    #[display("swiglu_gate_up_dual_grad")]
    SwiGluGateUpDualGrad = 2,
}

impl DualGemmBackwardKind {
    /// Decodes a raw 8-bit discriminant into [`DualGemmBackwardKind`].
    ///
    /// # Arguments
    ///
    /// * `raw` - Raw discriminant (`0..=2`).
    #[must_use]
    pub const fn from_raw(raw: u8) -> Self {
        match raw {
            1 => Self::QkvTripleGradSharedNormX,
            2 => Self::SwiGluGateUpDualGrad,
            _ => Self::InputAndWeightGradSharedDy,
        }
    }

    /// Returns the raw 8-bit discriminant of this [`DualGemmBackwardKind`].
    #[must_use]
    pub const fn as_raw(self) -> u8 {
        self as u8
    }
}

/// Forward-to-backward activation checkpointing and rematerialization policy (`ActivationRematPolicyKind`).
#[repr(u8)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Display)]
pub enum ActivationRematPolicyKind {
    /// Retain all forward intermediate tensors in HBM (`0`).
    #[display("materialize_all")]
    MaterializeAll = 0,
    /// Elide `[B, H, Q, K]` attention scores and retain only compact `[B, H, Q]` `f32` `LSE` (`1`).
    #[default]
    #[display("save_on_chip_lse_only")]
    SaveOnChipLseOnly = 1,
    /// Recompute `RMSNorm` and `SiLU`/`GELU` elementwise activations on-chip during backward (`2`).
    #[display("remat_norm_and_activation")]
    RematNormAndActivation = 2,
}

impl ActivationRematPolicyKind {
    /// Decodes a raw 8-bit policy discriminant into [`ActivationRematPolicyKind`].
    ///
    /// # Arguments
    ///
    /// * `raw` - Raw policy discriminant (`0..=2`).
    #[must_use]
    pub const fn from_raw(raw: u8) -> Self {
        match raw {
            0 => Self::MaterializeAll,
            2 => Self::RematNormAndActivation,
            _ => Self::SaveOnChipLseOnly,
        }
    }

    /// Returns the raw 8-bit discriminant of this [`ActivationRematPolicyKind`].
    #[must_use]
    pub const fn as_raw(self) -> u8 {
        self as u8
    }
}

/// Whole-step `(forward + backward + AllReduce + AdamW)` compiler fusion schedule classification (`WholeStepFusionScheduleKind`).
#[repr(u8)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Display)]
pub enum WholeStepFusionScheduleKind {
    /// `JAX 0.12.1+` `shard_map` + `value_and_grad` + donated `AdamW` whole-step schedule (`0`).
    #[default]
    #[display("jax_shard_map_value_and_grad_adamw")]
    JaxShardMapValueAndGradAdamW = 0,
    /// `PyTorch / TorchTPU` `TorchDynamo` `AOTAutograd` + fused `FP32`-master `AdamW` schedule (`1`).
    #[display("torchdynamo_aot_autograd_adamw")]
    TorchDynamoAotAutogradAdamW = 1,
    /// `TensorFlow 2.22+` `XLA_TPU_JIT` `CrossReplicaSum` + `ResourceApplyAdam` schedule (`2`).
    #[display("tf_xla_jit_cross_replica_adamw")]
    TfXlaJitCrossReplicaAdamW = 2,
}

impl WholeStepFusionScheduleKind {
    /// Decodes a raw 8-bit discriminant into [`WholeStepFusionScheduleKind`].
    ///
    /// # Arguments
    ///
    /// * `raw` - Raw schedule discriminant (`0..=2`).
    #[must_use]
    pub const fn from_raw(raw: u8) -> Self {
        match raw {
            1 => Self::TorchDynamoAotAutogradAdamW,
            2 => Self::TfXlaJitCrossReplicaAdamW,
            _ => Self::JaxShardMapValueAndGradAdamW,
        }
    }

    /// Returns the raw 8-bit discriminant of this [`WholeStepFusionScheduleKind`].
    #[must_use]
    pub const fn as_raw(self) -> u8 {
        self as u8
    }
}

/// Master-parameter precision and cast-fusion policy for large-LLM optimizer updates (`MasterWeightPrecisionPolicy`).
#[repr(u8)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Display)]
pub enum MasterWeightPrecisionPolicy {
    /// Mutate `BF16` weights in-place with Kahan/stochastic error compensation (`0`).
    #[display("bf16_in_place_with_kahan_comp")]
    Bf16InPlaceWithKahanComp = 0,
    /// Maintain `FP32` master weights and fuse `FP32 -> BF16` RNE conversion directly into panel reads (`1`).
    #[default]
    #[display("fp32_master_fused_cast_into_pack")]
    Fp32MasterFusedCastIntoPack = 1,
}

impl MasterWeightPrecisionPolicy {
    /// Decodes a raw 8-bit discriminant into [`MasterWeightPrecisionPolicy`].
    ///
    /// # Arguments
    ///
    /// * `raw` - Raw policy discriminant (`0..=1`).
    #[must_use]
    pub const fn from_raw(raw: u8) -> Self {
        match raw {
            0 => Self::Bf16InPlaceWithKahanComp,
            _ => Self::Fp32MasterFusedCastIntoPack,
        }
    }

    /// Returns the raw 8-bit discriminant of this [`MasterWeightPrecisionPolicy`].
    #[must_use]
    pub const fn as_raw(self) -> u8 {
        self as u8
    }
}

/// Fused backward weight-gradient (`dW = X^T @ dY`) and `AdamW` optimizer update strategy (`FusedBackwardUpdateKind`).
#[repr(u8)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Display)]
pub enum FusedBackwardUpdateKind {
    /// Materialize intermediate `[K, N]` `dW` buffer before running `AdamW` (`0`).
    #[display("separate_grad_and_adamw")]
    SeparateGradAndAdamW = 0,
    /// Stream `64x64` rank-`B` outer-product `dW` tiles directly into `FP32`-master `(W, M, V)` `AdamW` (`1`).
    #[default]
    #[display("streaming_outer_product_into_fp32_master_adamw")]
    StreamingOuterProductIntoFp32MasterAdamW = 1,
    /// Stream `64x64` rank-`B` outer-product `dW` tiles directly into `BF16` Kahan-compensated `AdamW` (`2`).
    #[display("streaming_outer_product_into_bf16_kahan_adamw")]
    StreamingOuterProductIntoBf16KahanAdamW = 2,
}

impl FusedBackwardUpdateKind {
    /// Decodes a raw 8-bit discriminant into [`FusedBackwardUpdateKind`].
    ///
    /// # Arguments
    ///
    /// * `raw` - Raw update kind discriminant (`0..=2`).
    #[must_use]
    pub const fn from_raw(raw: u8) -> Self {
        match raw {
            0 => Self::SeparateGradAndAdamW,
            2 => Self::StreamingOuterProductIntoBf16KahanAdamW,
            _ => Self::StreamingOuterProductIntoFp32MasterAdamW,
        }
    }

    /// Returns the raw 8-bit discriminant of this [`FusedBackwardUpdateKind`].
    #[must_use]
    pub const fn as_raw(self) -> u8 {
        self as u8
    }
}

/// Strongly-typed scalar hyperparameter packet for fused streaming `AdamW` tile updates (`AdamWHyperparamPacket`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AdamWHyperparamPacket {
    /// Effective step learning rate (`lr`).
    pub lr: f32,
    /// Exponential decay rate for the first moment (`beta1`, e.g. `0.9`).
    pub beta1: f32,
    /// Exponential decay rate for the second moment (`beta2`, e.g. `0.999`).
    pub beta2: f32,
    /// Numerical stability epsilon (`eps`, e.g. `1e-8` or `1e-12`).
    pub eps: f32,
    /// Decoupled weight decay multiplier (`weight_decay`, e.g. `1e-2` or `1e-4`).
    pub weight_decay: f32,
    /// Precomputed inverse bias-correction factor `1.0 / (1.0 - beta1^t)`.
    pub b1_inv: f32,
    /// Precomputed inverse bias-correction factor `1.0 / (1.0 - beta2^t)`.
    pub b2_inv: f32,
}

impl AdamWHyperparamPacket {
    /// Constructs a canonical step-`t` [`AdamWHyperparamPacket`] with checked positive step index.
    ///
    /// # Arguments
    ///
    /// * `lr` - Step learning rate.
    /// * `beta1` - First-moment decay (`0.0..1.0`).
    /// * `beta2` - Second-moment decay (`0.0..1.0`).
    /// * `eps` - Denominator stability epsilon (`> 0.0`).
    /// * `weight_decay` - Decoupled weight decay coefficient (`>= 0.0`).
    /// * `step_t` - 1-based optimizer step index (`>= 1`).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::FusedBackwardAdamWTileError`] if `step_t == 0` or hyperparameters are non-finite / out of range.
    pub fn for_step(
        lr: f32,
        beta1: f32,
        beta2: f32,
        eps: f32,
        weight_decay: f32,
        step_t: u32,
    ) -> LibTpuResult<Self> {
        if step_t == 0
            || !lr.is_finite()
            || !(0.0..1.0).contains(&beta1)
            || !(0.0..1.0).contains(&beta2)
            || !eps.is_finite()
            || eps <= 0.0
            || !weight_decay.is_finite()
            || weight_decay < 0.0
        {
            return Err(LibTpuError::fused_backward_adamw_tile_error(
                "adamw_hyperparam_packet",
                0,
                0,
                0,
                "f32",
                format!(
                    "Invalid AdamW hyperparameters (step={step_t}, lr={lr}, beta1={beta1}, beta2={beta2}, eps={eps}, wd={weight_decay})"
                ),
            ));
        }
        let step_i32 = i32::try_from(step_t).unwrap_or(i32::MAX);
        let b1_denom = (1.0_f32 - beta1.powi(step_i32)).max(f32::MIN_POSITIVE);
        let b2_denom = (1.0_f32 - beta2.powi(step_i32)).max(f32::MIN_POSITIVE);
        Ok(Self {
            lr,
            beta1,
            beta2,
            eps,
            weight_decay,
            b1_inv: 1.0_f32 / b1_denom,
            b2_inv: 1.0_f32 / b2_denom,
        })
    }

    /// Returns the per-step multiplicative parameter decay factor `1.0 - lr * weight_decay`.
    #[must_use]
    pub fn weight_decay_multiplier(self) -> f32 {
        self.lr.mul_add(-self.weight_decay, 1.0_f32)
    }
}

/// Minimum supported physical KV-cache page block size in tokens (`16`).
pub const MIN_PAGED_KV_BLOCK_TOKENS: u16 = 16;

/// Maximum supported physical KV-cache page block size in tokens (`256`).
pub const MAX_PAGED_KV_BLOCK_TOKENS: u16 = 256;

/// Maximum `M` row threshold classified as skinny-`M` autoregressive LLM decode (`16`).
pub const MAX_SKINNY_DECODE_ROWS: u16 = 16;

/// Upstream narrow-precision or master-weight `Convert` folded directly into `DotGeneral` panel packing (`DotOperandCastFoldKind`).
#[repr(u8)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Display)]
pub enum DotOperandCastFoldKind {
    /// Operand enters `DotGeneral` directly without a folded `Convert` producer (`0`).
    #[default]
    #[display("no_cast_fold")]
    NoCastFold = 0,
    /// `Convert(F8E4M3FN -> BF16/F32)` folded into SIMD LUT `FP8 -> bf16x2` panel packing (`1`).
    #[display("fp8_e4m3_to_bf16_pair")]
    Fp8E4m3ToBf16Pair = 1,
    /// `Convert(F8E5M2 -> BF16/F32)` folded into SIMD LUT `FP8 -> bf16x2` panel packing (`2`).
    #[display("fp8_e5m2_to_bf16_pair")]
    Fp8E5m2ToBf16Pair = 2,
    /// `Convert(BF16 -> F32)` folded directly into native `bf16x2` -> `F32`-accumulating GEMM (`3`).
    #[display("bf16_to_f32_accum")]
    Bf16ToF32Accum = 3,
    /// `Convert(F32 -> BF16)` (e.g. Keras 3 / AMP `F32` master weights) quantized once into cached `bf16x2` panels (`4`).
    #[display("f32_master_weight_to_bf16_pair")]
    F32MasterWeightToBf16Pair = 4,
}

impl DotOperandCastFoldKind {
    /// Decodes a raw 8-bit discriminant into [`DotOperandCastFoldKind`].
    ///
    /// # Arguments
    ///
    /// * `raw` - Raw fold-kind discriminant (`0..=4`).
    #[must_use]
    pub const fn from_raw(raw: u8) -> Self {
        match raw {
            1 => Self::Fp8E4m3ToBf16Pair,
            2 => Self::Fp8E5m2ToBf16Pair,
            3 => Self::Bf16ToF32Accum,
            4 => Self::F32MasterWeightToBf16Pair,
            _ => Self::NoCastFold,
        }
    }

    /// Returns the raw 8-bit discriminant of this [`DotOperandCastFoldKind`].
    #[must_use]
    pub const fn as_raw(self) -> u8 {
        self as u8
    }

    /// Returns `true` when an upstream `Convert` op has been folded into this `DotGeneral` operand.
    #[must_use]
    pub const fn is_folded(self) -> bool {
        !matches!(self, Self::NoCastFold)
    }

    /// Returns `true` when this operand packs into `bf16x2` SIMD panels (`BFMMLA` / `AMX-BF16` / `AVX-512_BF16`).
    #[must_use]
    pub const fn packs_to_bf16_pair(self) -> bool {
        !matches!(self, Self::NoCastFold)
    }
}

/// Checked power-of-two physical KV-cache page block width in tokens (`16..=256`, `PagedKvBlockSizeTokens`).
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Display, From, Into)]
#[display("{_0}_tokens_per_page")]
pub struct PagedKvBlockSizeTokens(pub u16);

impl PagedKvBlockSizeTokens {
    /// Validates a power-of-two KV-cache page block width within `16..=256` tokens.
    ///
    /// # Arguments
    ///
    /// * `tokens` - Candidate page size in tokens (`16`, `32`, `64`, `128`, or `256`).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::InvalidArgument`] if `tokens` is outside `16..=256` or not a power of two.
    pub fn new(tokens: u16) -> LibTpuResult<Self> {
        if !(MIN_PAGED_KV_BLOCK_TOKENS..=MAX_PAGED_KV_BLOCK_TOKENS).contains(&tokens)
            || !tokens.is_power_of_two()
        {
            return Err(LibTpuError::InvalidArgument {
                parameter: "paged_kv_block_size_tokens",
                reason: format!(
                    "Paged KV block size {tokens} must be a power of two in {MIN_PAGED_KV_BLOCK_TOKENS}..={MAX_PAGED_KV_BLOCK_TOKENS}"
                ),
            });
        }
        Ok(Self(tokens))
    }

    /// Returns the validated token count per KV page as `u16`.
    #[must_use]
    pub const fn as_u16(self) -> u16 {
        self.0
    }

    /// Returns the validated token count per KV page widened to `usize`.
    #[must_use]
    pub const fn as_usize(self) -> usize {
        self.0 as usize
    }
}

/// Checked skinny-`M` autoregressive decode row count (`1..=16`, `DecodeSkinnyRowCount`).
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Display, From, Into)]
#[display("skinny_m_{_0}")]
pub struct DecodeSkinnyRowCount(pub u16);

impl DecodeSkinnyRowCount {
    /// Validates an explicit skinny-`M` decode row count in `1..=16`.
    ///
    /// # Arguments
    ///
    /// * `rows` - Candidate decode batch row count (`1..=16`).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::InvalidArgument`] if `rows == 0` or `rows > MAX_SKINNY_DECODE_ROWS`.
    pub fn new(rows: u16) -> LibTpuResult<Self> {
        if rows == 0 || rows > MAX_SKINNY_DECODE_ROWS {
            return Err(LibTpuError::InvalidArgument {
                parameter: "decode_skinny_row_count",
                reason: format!(
                    "Decode skinny row count {rows} must be in 1..={MAX_SKINNY_DECODE_ROWS}"
                ),
            });
        }
        Ok(Self(rows))
    }

    /// Classifies an arbitrary GEMM `M` row extent as `Some(DecodeSkinnyRowCount)` when `1 <= rows_m <= 16`.
    ///
    /// # Arguments
    ///
    /// * `rows_m` - Effective GEMM `M` row count.
    #[must_use]
    pub const fn classify(rows_m: usize) -> Option<Self> {
        if rows_m >= 1 && rows_m <= MAX_SKINNY_DECODE_ROWS as usize {
            #[allow(clippy::cast_possible_truncation)]
            Some(Self(rows_m as u16))
        } else {
            None
        }
    }

    /// Returns the skinny-`M` row count as `u16`.
    #[must_use]
    pub const fn as_u16(self) -> u16 {
        self.0
    }

    /// Returns the skinny-`M` row count widened to `usize`.
    #[must_use]
    pub const fn as_usize(self) -> usize {
        self.0 as usize
    }
}

/// Target shell syntax for `python -m libtpu --print-env --shell=...` zero-code environment export (`ShellEnvExportSyntax`).
#[repr(u8)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Display)]
pub enum ShellEnvExportSyntax {
    /// POSIX `sh` / `bash` / `zsh` (`export KEY='VALUE'`, `0`).
    #[default]
    #[display("sh")]
    PosixSh = 0,
    /// `fish` shell (`set -gx KEY 'VALUE';`, `1`).
    #[display("fish")]
    FishShell = 1,
    /// PowerShell (`$env:KEY = 'VALUE'`, `2`).
    #[display("powershell")]
    PowerShell = 2,
    /// Windows Command Prompt (`set "KEY=VALUE"`, `3`).
    #[display("cmd")]
    WindowsCmd = 3,
    /// Machine-readable JSON object (`{"KEY": "VALUE"}`, `4`).
    #[display("json")]
    JsonDict = 4,
}

impl ShellEnvExportSyntax {
    /// Parses a CLI `--shell` argument token into [`ShellEnvExportSyntax`].
    ///
    /// # Arguments
    ///
    /// * `name` - Case-insensitive shell token (`"sh"`, `"bash"`, `"zsh"`, `"fish"`, `"powershell"`, `"pwsh"`, `"cmd"`, `"json"`).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::InvalidArgument`] if `name` is unrecognized.
    pub fn from_cli_name(name: &str) -> LibTpuResult<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "sh" | "bash" | "zsh" | "posix" => Ok(Self::PosixSh),
            "fish" => Ok(Self::FishShell),
            "powershell" | "pwsh" => Ok(Self::PowerShell),
            "cmd" | "bat" => Ok(Self::WindowsCmd),
            "json" => Ok(Self::JsonDict),
            other => Err(LibTpuError::InvalidArgument {
                parameter: "shell",
                reason: format!(
                    "Expected 'sh', 'fish', 'powershell', 'cmd', or 'json', got '{other}'"
                ),
            }),
        }
    }

    /// Returns the canonical lowercase CLI token for this [`ShellEnvExportSyntax`].
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::PosixSh => "sh",
            Self::FishShell => "fish",
            Self::PowerShell => "powershell",
            Self::WindowsCmd => "cmd",
            Self::JsonDict => "json",
        }
    }

    /// Returns the raw 8-bit discriminant of this [`ShellEnvExportSyntax`].
    #[must_use]
    pub const fn as_raw(self) -> u8 {
        self as u8
    }
}
