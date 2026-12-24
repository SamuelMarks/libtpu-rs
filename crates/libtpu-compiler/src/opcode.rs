//! TPU instruction opcode definitions and operation classification (`TpuOpCode`, `InstructionAttrs`, `TpuInstructionBundle`).

use crate::error::{LibTpuError, LibTpuResult};
use crate::types::Shape;
use num_enum::{IntoPrimitive, TryFromPrimitive};

/// Supported TPU instruction opcodes in a `CompiledProgram` VLIW instruction bundle.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, TryFromPrimitive, IntoPrimitive)]
pub enum TpuOpCode {
    /// Identity / copy input 0 to output 0 (`0`).
    Identity = 0,
    /// Elementwise 32-bit float addition (`output[i] = input0[i] + input1[i]`) (`1`).
    AddF32 = 1,
    /// Elementwise 32-bit integer addition (`output[i] = input0[i] + input1[i]`) (`2`).
    AddS32 = 2,
    /// Elementwise 32-bit float multiplication (`output[i] = input0[i] * input1[i]`) (`3`).
    MulF32 = 3,
    /// Bitwise XOR of raw byte buffers (`output[i] = input0[i] ^ input1[i]`) (`4`).
    XorBytes = 4,
    /// Elementwise 32-bit float subtraction (`output[i] = input0[i] - input1[i]`) (`5`).
    SubF32 = 5,
    /// Elementwise 32-bit float division (`output[i] = input0[i] / input1[i]`) (`6`).
    DivF32 = 6,
    /// Elementwise 32-bit float maximum (`output[i] = input0[i].max(input1[i])`) (`7`).
    MaxF32 = 7,
    /// Elementwise 32-bit float minimum (`output[i] = input0[i].min(input1[i])`) (`8`).
    MinF32 = 8,
    /// Matrix multiplication / `dot_general` on the MXU systolic array (`9`).
    DotGeneralF32 = 9,
    /// Unary 32-bit float negation (`output[i] = -input0[i]`) (`10`).
    NegF32 = 10,
    /// Unary 32-bit float exponential (`output[i] = input0[i].exp()`) (`11`).
    ExpF32 = 11,
    /// Unary 32-bit float hyperbolic tangent (`output[i] = input0[i].tanh()`) (`12`).
    TanhF32 = 12,
    /// Reduction sum across elements (`output[0] = sum(input0)`) (`13`).
    ReduceSumF32 = 13,
    /// Multi-device `AllReduce` collective sum (`14`).
    AllReduceSumF32 = 14,
    /// Custom call (`TpuCustomCall` / `XLA_FFI`) (`15`).
    CustomCall = 15,
    /// Elementwise absolute value (`output[i] = input0[i].abs()`) (`16`).
    Abs = 16,
    /// Elementwise natural logarithm (`output[i] = input0[i].ln()`) (`17`).
    Log = 17,
    /// Elementwise square root (`output[i] = input0[i].sqrt()`) (`18`).
    Sqrt = 18,
    /// Elementwise reciprocal square root (`output[i] = 1.0 / input0[i].sqrt()`) (`19`).
    Rsqrt = 19,
    /// Elementwise sine (`output[i] = input0[i].sin()`) (`20`).
    Sine = 20,
    /// Elementwise cosine (`output[i] = input0[i].cos()`) (`21`).
    Cosine = 21,
    /// Elementwise floor (`output[i] = input0[i].floor()`) (`22`).
    Floor = 22,
    /// Elementwise ceiling (`output[i] = input0[i].ceil()`) (`23`).
    Ceil = 23,
    /// Elementwise logical/bitwise NOT (`24`).
    Not = 24,
    /// Elementwise remainder (`output[i] = input0[i] % input1[i]`) (`25`).
    Rem = 25,
    /// Elementwise bitwise/logical AND (`26`).
    And = 26,
    /// Elementwise bitwise/logical OR (`27`).
    Or = 27,
    /// Elementwise equality comparison (`output[i] = (input0[i] == input1[i])`) (`28`).
    CompareEq = 28,
    /// Elementwise less-than comparison (`output[i] = (input0[i] < input1[i])`) (`29`).
    CompareLt = 29,
    /// Elementwise greater-than comparison (`output[i] = (input0[i] > input1[i])`) (`30`).
    CompareGt = 30,
    /// Ternary elementwise select (`output[i] = cond[i] != 0 ? on_true[i] : on_false[i]`) (`31`).
    Select = 31,
    /// Index sequence generation (`output[i] = i`) (`32`).
    Iota = 32,
    /// Elementwise order reversal (`output[i] = input0[N - 1 - i]`) (`33`).
    Reverse = 33,
    /// Reduction maximum across elements (`34`).
    ReduceMax = 34,
    /// Reduction minimum across elements (`35`).
    ReduceMin = 35,
    /// Reshape / bitcast view transformation (`36`).
    Reshape = 36,
    /// Coordinate-permuting tensor transpose (`37`).
    Transpose = 37,
    /// Coordinate-expanding tensor broadcast (`38`).
    BroadcastInDim = 38,
    /// Strided sub-tensor slice extraction (`39`).
    Slice = 39,
    /// Multi-tensor concatenation along an axis (`40`).
    Concatenate = 40,
    /// Elementwise data type conversion (`41`).
    Convert = 41,
    /// Dense constant literal emission (`42`).
    Constant = 42,
    /// Cross-replica `AllGather` collective (`43`).
    AllGather = 43,
    /// Cross-replica `ReduceScatter` collective (`44`).
    ReduceScatter = 44,
    /// Elementwise bitwise left shift (`output[i] = input0[i] << input1[i]`) (`45`).
    ShiftLeft = 45,
    /// Elementwise arithmetic right shift (`output[i] = input0[i] >> input1[i]`) (`46`).
    ShiftRightArithmetic = 46,
    /// Elementwise logical right shift (`output[i] = (input0[i] as u32) >> input1[i]`) (`47`).
    ShiftRightLogical = 47,
    /// Elementwise population count (`output[i] = input0[i].count_ones()`) (`48`).
    PopulationCount = 48,
    /// Elementwise count leading zeros (`output[i] = input0[i].leading_zeros()`) (`49`).
    CountLeadingZeros = 49,
    /// 1D/2D/3D spatial convolution (`stablehlo.convolution`) (`50`).
    Convolution = 50,
    /// Indexed tensor gather (`stablehlo.gather`) (`51`).
    Gather = 51,
    /// Indexed tensor scatter update (`stablehlo.scatter`) (`52`).
    Scatter = 52,
    /// Dynamic sub-tensor slice extraction (`stablehlo.dynamic_slice`) (`53`).
    DynamicSlice = 53,
    /// Dynamic sub-tensor in-place slice update (`stablehlo.dynamic_update_slice`) (`54`).
    DynamicUpdateSlice = 54,
    /// Sliding-window reduction (`stablehlo.reduce_window`) (`55`).
    ReduceWindow = 55,
    /// Ascending/descending tensor sort (`stablehlo.sort`) (`56`).
    Sort = 56,
    /// Deterministic ThreeFry/Philox pseudo-random bit generator (`stablehlo.rng_bit_generator`) (`57`).
    RngBitGenerator = 57,
    /// Elementwise exponential minus one (`output[i] = input0[i].exp_m1()`) (`58`).
    Expm1 = 58,
    /// Elementwise natural logarithm of one plus input (`output[i] = input0[i].ln_1p()`) (`59`).
    Log1p = 59,
    /// Elementwise logistic sigmoid (`output[i] = 1.0 / (1.0 + (-input0[i]).exp())`) (`60`).
    Logistic = 60,
    /// Elementwise signum (`-1.0`, `0.0`, or `1.0`) (`61`).
    Sign = 61,
    /// Elementwise finiteness predicate (`output[i] = input0[i].is_finite()`) (`62`).
    IsFinite = 62,
    /// Elementwise tangent (`output[i] = input0[i].tan()`) (`63`).
    Tan = 63,
    /// Elementwise cube root (`output[i] = input0[i].cbrt()`) (`64`).
    Cbrt = 64,
    /// Elementwise round to nearest even integer (`output[i] = input0[i].round_ties_even()`) (`65`).
    RoundNearestEven = 65,
    /// Elementwise round to nearest integer away from zero (`output[i] = input0[i].round()`) (`66`).
    RoundNearestAfz = 66,
    /// Elementwise four-quadrant arc tangent (`output[i] = input0[i].atan2(input1[i])`) (`67`).
    Atan2 = 67,
    /// Elementwise exponentiation (`output[i] = input0[i].powf(input1[i])`) (`68`).
    Pow = 68,
    /// Ternary elementwise clamp (`output[i] = operand[i].clamp(min[i], max[i])`) (`69`).
    Clamp = 69,
    /// Edge and interior tensor padding (`stablehlo.pad`) (`70`).
    Pad = 70,
    /// Lower-triangular Cholesky matrix factorization (`stablehlo.cholesky`) (`71`).
    Cholesky = 71,
    /// Triangular linear system solver (`stablehlo.triangular_solve`) (`72`).
    TriangularSolve = 72,
    /// Fast Fourier Transform magnitude/real projection (`stablehlo.fft`) (`73`).
    Fft = 73,
    /// Top-K largest elements selection (`chlo.top_k` / `ApproxTopK`) (`74`).
    TopK = 74,
    /// Uniform affine quantization (`stablehlo.uniform_quantize`) (`75`).
    UniformQuantize = 75,
    /// Uniform affine dequantization (`stablehlo.uniform_dequantize`) (`76`).
    UniformDequantize = 76,
    /// Cross-replica ICI `CollectivePermute` (`stablehlo.collective_permute`) (`77`).
    CollectivePermute = 77,
    /// Cross-replica ICI `AllToAll` (`stablehlo.all_to_all`) (`78`).
    AllToAll = 78,
    /// Elementwise Gauss error function (`chlo.erf` / `mhlo.erf`) (`79`).
    Erf = 79,
    /// Structured bounded loop (`stablehlo.while` / `scf.for`) (`80`).
    While = 80,
    /// Structured conditional branch (`stablehlo.if` / `stablehlo.case`) (`81`).
    Conditional = 81,
    /// Sub-computation call (`func.call` / HLO `call`) (`82`).
    Call = 82,
    /// Multi-tensor tuple construction (`stablehlo.tuple`) (`83`).
    Tuple = 83,
    /// Tuple member extraction (`stablehlo.get_tuple_element`) (`84`).
    GetTupleElement = 84,
    /// Compiler optimization barrier (`stablehlo.optimization_barrier`) (`85`).
    OptimizationBarrier = 85,
    /// Token dependency join (`stablehlo.after_all`) (`86`).
    AfterAll = 86,
    /// Host-to-device streaming infeed (`stablehlo.infeed`) (`87`).
    Infeed = 87,
    /// Device-to-host streaming outfeed (`stablehlo.outfeed`) (`88`).
    Outfeed = 88,
    /// Cross-core / cross-host channel send (`stablehlo.send`) (`89`).
    Send = 89,
    /// Cross-core / cross-host channel receive (`stablehlo.recv`) (`90`).
    Recv = 90,
    /// Logical replica index query (`stablehlo.replica_id`) (`91`).
    ReplicaId = 91,
    /// Logical SPMD partition index query (`stablehlo.partition_id`) (`92`).
    PartitionId = 92,
    /// Batch normalization inference (`stablehlo.batch_norm_inference`) (`93`).
    BatchNormInference = 93,
    /// Batch normalization training forward pass (`stablehlo.batch_norm_training`) (`94`).
    BatchNormTraining = 94,
    /// Batch normalization backward gradient pass (`stablehlo.batch_norm_grad`) (`95`).
    BatchNormGrad = 95,
    /// Windowed argmax selection and gradient scatter (`stablehlo.select_and_scatter`) (`96`).
    SelectAndScatter = 96,
    /// Complex number construction from `(real, imag)` (`stablehlo.complex`) (`97`).
    Complex = 97,
    /// Real part extraction from complex tensor (`stablehlo.real`) (`98`).
    Real = 98,
    /// Imaginary part extraction from complex tensor (`stablehlo.imag`) (`99`).
    Imag = 99,
    /// Width-preserving bitcast conversion (`stablehlo.bitcast_convert`) (`100`).
    BitcastConvert = 100,
    /// Elementwise IEEE-754 next representable floating-point value toward target (`chlo.next_after` / `stablehlo.next_after`) (`101`).
    NextAfter = 101,
    /// Runtime shape-parameterized tensor broadcast (`stablehlo.dynamic_broadcast_in_dim`) (`102`).
    DynamicBroadcastInDim = 102,
    /// Runtime padding/dilation parameterized spatial convolution (`stablehlo.dynamic_conv`) (`103`).
    DynamicConv = 103,
    /// Runtime slice-size parameterized tensor gather (`stablehlo.dynamic_gather`) (`104`).
    DynamicGather = 104,
    /// Runtime output-shape parameterized index sequence generation (`stablehlo.dynamic_iota`) (`105`).
    DynamicIota = 105,
    /// Runtime edge/interior padding tensor operation (`stablehlo.dynamic_pad`) (`106`).
    DynamicPad = 106,
    /// Runtime output-shape parameterized tensor reshape (`stablehlo.dynamic_reshape`) (`107`).
    DynamicReshape = 107,
    /// Runtime start/limit/stride tensor slice extraction (`stablehlo.real_dynamic_slice`) (`108`).
    RealDynamicSlice = 108,
    /// Queries the runtime dynamic extent of a bounded tensor dimension (`stablehlo.get_dimension_size`) (`109`).
    GetDimensionSize = 109,
    /// Sets the runtime dynamic extent of a bounded tensor dimension (`stablehlo.set_dimension_size`) (`110`).
    SetDimensionSize = 110,
    /// Cross-replica ICI `CollectiveBroadcast` (`stablehlo.collective_broadcast`) (`111`).
    CollectiveBroadcast = 111,
    /// Cross-replica variable-length `RaggedAllToAll` (`stablehlo.ragged_all_to_all`) (`112`).
    RaggedAllToAll = 112,
    /// Asynchronous channel send completion barrier (`stablehlo.send_done`) (`113`).
    SendDone = 113,
    /// Asynchronous channel receive completion barrier (`stablehlo.recv_done`) (`114`).
    RecvDone = 114,
    /// Elementwise complex conjugate (`chlo.conj` / `stablehlo.conj`) (`115`).
    Conj = 115,
    /// Elementwise inverse hyperbolic cosine (`chlo.acosh` / HLO `acosh`) (`116`).
    Acosh = 116,
    /// Elementwise inverse hyperbolic sine (`chlo.asinh` / HLO `asinh`) (`117`).
    Asinh = 117,
    /// Elementwise inverse hyperbolic tangent (`chlo.atanh` / HLO `atanh`) (`118`).
    Atanh = 118,
    /// Elementwise hyperbolic sine (`chlo.sinh` / HLO `sinh`) (`119`).
    Sinh = 119,
    /// Elementwise hyperbolic cosine (`chlo.cosh` / HLO `cosh`) (`120`).
    Cosh = 120,
    /// Elementwise inverse cosine (`chlo.acos` / HLO `acos`) (`121`).
    Acos = 121,
    /// Elementwise inverse sine (`chlo.asin` / HLO `asin`) (`122`).
    Asin = 122,
    /// Elementwise inverse tangent (`chlo.atan` / HLO `atan`) (`123`).
    Atan = 123,
    /// Elementwise complementary Gauss error function (`chlo.erfc` / HLO `erfc`) (`124`).
    Erfc = 124,
    /// Elementwise natural logarithm of absolute Gamma function (`chlo.lgamma` / HLO `lgamma`) (`125`).
    Lgamma = 125,
    /// Elementwise logarithmic derivative of Gamma function (`chlo.digamma` / HLO `digamma`) (`126`).
    Digamma = 126,
    /// Elementwise exponentially scaled modified Bessel function of order 1 (`chlo.bessel_i1e`) (`127`).
    BesselI1e = 127,
    /// Mantissa/exponent precision truncation (`stablehlo.reduce_precision`) (`128`).
    ReducePrecision = 128,
    /// Mosaic TPU asynchronous DMA descriptor enqueue (`tpu.enqueue_dma`) (`129`).
    OutboundDma = 129,
    /// Mosaic TPU asynchronous DMA completion wait (`tpu.wait_dma`) (`130`).
    WaitDma = 130,
    /// Mosaic TPU hardware semaphore atomic signal (`tpu.semaphore_signal`) (`131`).
    SemaphoreSignal = 131,
    /// Mosaic TPU hardware semaphore blocking wait (`tpu.semaphore_wait`) (`132`).
    SemaphoreWait = 132,
    /// Mosaic TPU VPU sublane broadcast (`tpu.broadcast_in_sublanes`) (`133`).
    BroadcastInSublanes = 133,
    /// Mosaic TPU XLU cross-lane sublane rotation (`tpu.rotate`) (`134`).
    RotateSublanes = 134,
    /// Fused 20-round `Threefry2x32` / 10-round `Philox4x32-10` counter-based PRNG and distribution epilogue (`135`).
    Threefry2x32Fused = 135,
    /// Elementwise inverse Gauss error function (`chlo.erf_inv` / XLA `erf_inv`) (`136`).
    ErfInv = 136,
    /// Multi-hop fused elementwise, reduction-epilogue, or dot-epilogue DAG ([`FusedElementwiseDag`]) (`137`).
    FusedElementwise = 137,
    /// Zero-allocation rank-2 matrix diagonal extraction (`out[i] = mat[i * cols + i]`) (`138`).
    DiagonalExtract = 138,
    /// Zero-allocation rank-2 matrix trace sum (`out[0] = sum_i mat[i * cols + i]`) (`139`).
    TraceSum = 139,
    /// Zero-allocation rank-1 vector outer product (`out[i * n + j] = lhs[i] * rhs[j]`) (`140`).
    OuterProductF32 = 140,
    /// Fused tiled online-softmax Multi-Head / Grouped-Query `FlashAttention` (`Q, K, V [, mask] -> O`) (`141`).
    FlashAttentionFused = 141,
    /// Fused targeted diagonal matrix contraction (`slice(diagonal(dot_general(A, B)))` -> `O(D * K)`) (`142`).
    SlicedDiagonalDot = 142,
    /// Fused `SparseCore` large-table (`rows >= 4,096`) embedding scatter-update + optional probed-row gather (`143`).
    SparseCoreEmbeddingUpdateFused = 143,
}

impl TpuOpCode {
    /// Converts a raw byte into a [`TpuOpCode`].
    ///
    /// # Arguments
    ///
    /// * `raw` - Raw opcode byte from serialized executable.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::DeserializationFailed`] if the byte does not match a known opcode.
    pub fn from_byte(raw: u8) -> LibTpuResult<Self> {
        Self::try_from(raw).map_err(|_| LibTpuError::DeserializationFailed {
            reason: format!("Unknown TpuOpCode byte {raw}"),
        })
    }

    /// Converts a raw opcode byte into a [`TpuOpCode`] returning [`LibTpuError::InvalidOpcode`].
    ///
    /// # Arguments
    ///
    /// * `raw` - Raw numeric opcode discriminant.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::InvalidOpcode`] if `raw` does not match a known [`TpuOpCode`].
    pub fn from_raw(raw: u8) -> LibTpuResult<Self> {
        Self::try_from(raw).map_err(|_| LibTpuError::InvalidOpcode {
            raw_opcode: u16::from(raw),
        })
    }

    /// Returns the number of input operands consumed by this opcode.
    #[must_use]
    pub const fn arity(self) -> usize {
        if matches!(
            self,
            Self::Select
                | Self::Scatter
                | Self::DynamicUpdateSlice
                | Self::Clamp
                | Self::BatchNormInference
                | Self::BatchNormTraining
                | Self::BatchNormGrad
                | Self::SelectAndScatter
                | Self::FlashAttentionFused
                | Self::SparseCoreEmbeddingUpdateFused
        ) {
            3
        } else if matches!(
            self,
            Self::Constant
                | Self::Iota
                | Self::DynamicIota
                | Self::AfterAll
                | Self::ReplicaId
                | Self::PartitionId
        ) {
            0
        } else if self.is_binary() {
            2
        } else {
            1
        }
    }

    /// Returns `true` if this opcode has observable side effects or non-deterministic state
    /// and therefore must not be deduplicated by CSE or eliminated by DCE.
    #[must_use]
    pub const fn has_side_effects(self) -> bool {
        matches!(
            self,
            Self::AllReduceSumF32
                | Self::CustomCall
                | Self::AllGather
                | Self::ReduceScatter
                | Self::RngBitGenerator
                | Self::CollectivePermute
                | Self::AllToAll
                | Self::CollectiveBroadcast
                | Self::RaggedAllToAll
                | Self::Infeed
                | Self::Outfeed
                | Self::Send
                | Self::Recv
                | Self::SendDone
                | Self::RecvDone
                | Self::OutboundDma
                | Self::WaitDma
                | Self::SemaphoreSignal
                | Self::SemaphoreWait
                | Self::OptimizationBarrier
                | Self::While
                | Self::Conditional
        )
    }

    /// Returns `true` if this opcode is a binary operation requiring at least 2 input buffers.
    #[must_use]
    pub const fn is_binary(self) -> bool {
        matches!(
            self,
            Self::AddF32
                | Self::AddS32
                | Self::MulF32
                | Self::XorBytes
                | Self::SubF32
                | Self::DivF32
                | Self::MaxF32
                | Self::MinF32
                | Self::DotGeneralF32
                | Self::Rem
                | Self::And
                | Self::Or
                | Self::CompareEq
                | Self::CompareLt
                | Self::CompareGt
                | Self::Concatenate
                | Self::ShiftLeft
                | Self::ShiftRightArithmetic
                | Self::ShiftRightLogical
                | Self::Convolution
                | Self::Gather
                | Self::DynamicSlice
                | Self::Atan2
                | Self::Pow
                | Self::Pad
                | Self::TriangularSolve
                | Self::Complex
                | Self::NextAfter
                | Self::DynamicConv
                | Self::DynamicGather
                | Self::DynamicPad
                | Self::SetDimensionSize
                | Self::OuterProductF32
                | Self::SlicedDiagonalDot
        )
    }

    /// Returns `true` if this opcode invokes the VPU transcendental unit.
    #[must_use]
    pub const fn is_transcendental(self) -> bool {
        matches!(
            self,
            Self::ExpF32
                | Self::TanhF32
                | Self::Log
                | Self::Sqrt
                | Self::Rsqrt
                | Self::Sine
                | Self::Cosine
                | Self::Expm1
                | Self::Log1p
                | Self::Logistic
                | Self::Tan
                | Self::Cbrt
                | Self::Atan2
                | Self::Pow
                | Self::Erf
                | Self::Acosh
                | Self::Asinh
                | Self::Atanh
                | Self::Sinh
                | Self::Cosh
                | Self::Acos
                | Self::Asin
                | Self::Atan
                | Self::Erfc
                | Self::ErfInv
                | Self::Lgamma
                | Self::Digamma
                | Self::BesselI1e
                | Self::FlashAttentionFused
        )
    }
}

/// Key operand encoding feeding a fused [`TpuOpCode::Threefry2x32Fused`] bundle.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PrngKeyInputMode {
    /// Single 32-bit or 64-bit integer seed operand (`PRNGKey(seed)` -> `[seed >> 32, seed & 0xFFFF_FFFF]`).
    ScalarSeed,
    /// Single packed `tensor<2xui32>` key tensor operand (`[k0, k1]`).
    PackedKey2xU32,
    /// Two separate scalar `ui32` key word operands (`operand_slots[0] = k0`, `operand_slots[1] = k1`).
    SplitKeyWords,
}

impl PrngKeyInputMode {
    /// Number of leading operand slots occupied by the PRNG key under this encoding.
    #[must_use]
    pub const fn key_operand_count(self) -> usize {
        match self {
            Self::ScalarSeed | Self::PackedKey2xU32 => 1,
            Self::SplitKeyWords => 2,
        }
    }
}

/// Counter-pair & output-lane combination schedule for Threefry `2x32` streams (`ThreefryStreamCombineMode`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ThreefryStreamCombineMode {
    /// Legacy planar halves `c0 = [0..M]`, `c1 = [M..2M]` -> `Concatenate(y0, y1, dim=0)`.
    #[default]
    PlanarConcat,
    /// JAX `0.12+` `jax_threefry_partitionable` 64-bit counter split (`c0 = idx >> 32`,
    ///
    /// `c1 = idx as u32`) combining random-bit streams via `XorBytes(y0, y1)` and key splits via `Concatenate(y0, y1, dim=1)`.
    PartitionableXor,
}

impl ThreefryStreamCombineMode {
    /// Returns `true` when this stream uses `jax_threefry_partitionable` (`PartitionableXor`) semantics.
    #[must_use]
    pub const fn is_partitionable_xor(self) -> bool {
        matches!(self, Self::PartitionableXor)
    }
}

/// Fused counter-based PRNG algorithm and downstream distribution epilogue attached to
/// [`TpuOpCode::Threefry2x32Fused`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RngDistributionFusionAttr {
    /// Raw 20-round `Threefry2x32` producing planar `[y0_0..y0_{M-1}, y1_0..y1_{M-1}]` `u32` words
    /// (used by `jax.random.split`, `jax.random.fold_in`, and `jax.random.bits`).
    RawBits {
        /// Key operand encoding (`ScalarSeed`, `PackedKey2xU32`, or `SplitKeyWords`).
        key_mode: PrngKeyInputMode,
        /// Number of `(c0, c1)` counter pairs `M` (`2 * M` total 32-bit words before optional tail slice).
        half_lanes: usize,
        /// Final output element count `N` (`<= 2 * M`, handling odd-shape zero-padded `iota` + tail slice).
        output_elems: usize,
        /// True when counters are implicit `iota(output_elems)` planar halves; false when explicit `[c0, c1]` operands follow the key operands.
        iota_counters: bool,
    },
    /// Fused `jax.random.split(key, K)` producing `[K, 2]` `U32` or `F32` elements.
    KeySplit {
        /// Key operand encoding (`ScalarSeed`, `PackedKey2xU32`, or `SplitKeyWords`).
        key_mode: PrngKeyInputMode,
        /// Number of split keys `K` (`2 * K` output scalars).
        num_keys: usize,
        /// True when a trailing `Convert(U32 -> F32)` was fused into the split epilogue.
        convert_to_f32: bool,
    },
    /// Fused `jax.random.uniform(key, shape, minval, maxval)` over `F32`:
    /// `max(minval, (f32::from_bits((bits >> mantissa_shift) | 0x3F80_0000) - 1.0) * (maxval - minval) + minval)`.
    UniformF32 {
        /// Key operand encoding (`ScalarSeed`, `PackedKey2xU32`, or `SplitKeyWords`).
        key_mode: PrngKeyInputMode,
        /// Number of `(c0, c1)` Threefry counter pairs `M` (`2 * M >= output_elems`).
        half_lanes: usize,
        /// Final `F32` output element count `N`.
        output_elems: usize,
        /// True when counters are implicit `iota(output_elems)` planar halves.
        iota_counters: bool,
        /// Logical right-shift count for IEEE-754 `f32` mantissa alignment (canonical `9` for 23-bit mantissa).
        mantissa_shift: u32,
        /// Optional compile-time IEEE-754 `f32::to_bits()` lower bound (`None` when read from trailing operand slot).
        const_minval_bits: Option<u32>,
        /// Optional compile-time IEEE-754 `f32::to_bits()` upper bound (`None` when read from trailing operand slot).
        const_maxval_bits: Option<u32>,
    },
    /// Fused `jax.random.normal(key, shape)` over `F32`:
    /// `erf_inv(uniform(bits, -0.99999994, 1.0)) * SQRT_2`.
    NormalF32 {
        /// Key operand encoding (`ScalarSeed`, `PackedKey2xU32`, or `SplitKeyWords`).
        key_mode: PrngKeyInputMode,
        /// Number of `(c0, c1)` Threefry counter pairs `M` (`2 * M >= output_elems`).
        half_lanes: usize,
        /// Final `F32` output element count `N`.
        output_elems: usize,
        /// True when counters are implicit `iota(output_elems)` planar halves.
        iota_counters: bool,
    },
    /// Fused `jax.random.randint(key, shape, minval, maxval)` over `S32`:
    ///
    /// 2-way `threefry_split(key)` -> dual `(hi_bits, lo_bits)` streams -> 64-bit modular reduction into `[minval, maxval)`.
    RandIntI32 {
        /// Key operand encoding (`ScalarSeed`, `PackedKey2xU32`, or `SplitKeyWords`).
        key_mode: PrngKeyInputMode,
        /// Number of `(c0, c1)` Threefry counter pairs `M` per stream (`2 * M >= output_elems`).
        half_lanes: usize,
        /// Final `S32` output element count `N`.
        output_elems: usize,
        /// Optional compile-time `i32` inclusive lower bound (`None` when read from trailing operand slot).
        const_minval: Option<i32>,
        /// Optional compile-time `i32` exclusive upper bound (`None` when read from trailing operand slot).
        const_maxval: Option<i32>,
    },
    /// Fused 10-round `Philox4x32-10` counter-based PRNG (`output_elems` `u32` words).
    Philox4x32 {
        /// Key operand encoding (`ScalarSeed`, `PackedKey2xU32`, or `SplitKeyWords`).
        key_mode: PrngKeyInputMode,
        /// Final `U32` output element count `N`.
        output_elems: usize,
    },
}

/// Strongly-typed online-softmax Multi-Head / Grouped-Query `FlashAttention` descriptor attached to
/// [`TpuOpCode::FlashAttentionFused`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FlashAttentionFusionAttr {
    /// Leading batch dimension `B` (`>= 1`).
    pub batch_size: usize,
    /// Number of query attention heads `H_q` (`>= 1`).
    pub num_q_heads: usize,
    /// Number of key/value attention heads `H_kv` (`>= 1`, divides `num_q_heads`).
    pub num_kv_heads: usize,
    /// Validated Grouped-Query Attention head replication factor (`H_q / H_kv`).
    pub gqa_ratio: crate::types::GqaHeadRatio,
    /// Query sequence length `Q` (`>= 1`).
    pub q_seq_len: usize,
    /// Key/Value sequence length `K` (`>= 1`).
    pub kv_seq_len: usize,
    /// Per-head embedding dimension `D` (`>= 1`).
    pub head_dim: usize,
    /// Pre-softmax attention score scale factor encoded as IEEE-754 `f32::to_bits(scale)`.
    pub scale_bits: u32,
    /// Masking topology applied to `[Q, K]` attention score tiles.
    pub mask_kind: crate::types::AttentionMaskKind,
    /// Whether post-softmax attention weights are quantized to `BF16` prior to `P @ V`.
    pub quantize_probs_bf16: bool,
}

/// Strongly-typed selector for producer `Convert(BF16 | F32 -> F8E4M3FN)` fusion on `DotGeneralF32`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DotFp8QuantizeOperands {
    /// Neither operand has a fused `F8E4M3FN` producer quantization.
    #[default]
    None,
    /// Only the left-hand operand is quantized on-the-fly to `F8E4M3FN`.
    LhsOnly,
    /// Only the right-hand operand is quantized on-the-fly to `F8E4M3FN`.
    RhsOnly,
    /// Both operands are quantized on-the-fly to `F8E4M3FN`.
    Both,
}

impl DotFp8QuantizeOperands {
    /// Returns `true` when the left-hand operand has fused `F8E4M3FN` quantization.
    #[must_use]
    pub const fn lhs(self) -> bool {
        matches!(self, Self::LhsOnly | Self::Both)
    }

    /// Returns `true` when the right-hand operand has fused `F8E4M3FN` quantization.
    #[must_use]
    pub const fn rhs(self) -> bool {
        matches!(self, Self::RhsOnly | Self::Both)
    }

    /// Returns `true` when at least one operand has fused `F8E4M3FN` quantization.
    #[must_use]
    pub const fn any(self) -> bool {
        !matches!(self, Self::None)
    }

    /// Enables fused `F8E4M3FN` quantization on the left-hand operand.
    #[must_use]
    pub const fn with_lhs(self) -> Self {
        match self {
            Self::None | Self::LhsOnly => Self::LhsOnly,
            Self::RhsOnly | Self::Both => Self::Both,
        }
    }

    /// Enables fused `F8E4M3FN` quantization on the right-hand operand.
    #[must_use]
    pub const fn with_rhs(self) -> Self {
        match self {
            Self::None | Self::RhsOnly => Self::RhsOnly,
            Self::LhsOnly | Self::Both => Self::Both,
        }
    }
}

/// Canonical total-order comparator direction recognized directly on `stablehlo.sort` regions
/// without constructing or traversing nested `sub_computations` (`SortComparatorKind`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SortComparatorKind {
    /// Canonical ascending IEEE-754 total-order comparator (`LT` / `LE`).
    AscendingTotalOrder,
    /// Canonical descending IEEE-754 total-order comparator (`GT` / `GE`).
    DescendingTotalOrder,
}

impl SortComparatorKind {
    /// Returns `true` when this comparator orders keys in descending (`GT` / `GE`) order.
    #[must_use]
    pub const fn is_descending(self) -> bool {
        matches!(self, Self::DescendingTotalOrder)
    }
}

/// Strongly-typed targeted diagonal contraction descriptor attached to [`TpuOpCode::SlicedDiagonalDot`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SlicedDiagonalDotAttr {
    /// Full left-hand row extent `M`.
    pub rows_m: usize,
    /// Shared contraction dimension `K`.
    pub inner_k: usize,
    /// Full right-hand column extent `N`.
    pub cols_n: usize,
    /// Starting diagonal element index (`>= 0`).
    pub diag_start: usize,
    /// Number of diagonal elements produced (`>= 0`).
    pub diag_count: usize,
    /// Diagonal step stride (`>= 1`).
    pub diag_stride: usize,
    /// Whether the left-hand `BF16`/`F32` input is quantized on-the-fly to `F8E4M3FN` before accumulation.
    pub lhs_quantize_fp8_e4m3: bool,
    /// Whether the right-hand `BF16`/`F32` input is quantized on-the-fly to `F8E4M3FN` before accumulation.
    pub rhs_quantize_fp8_e4m3: bool,
    /// Systolic `K`-reduction tree grouping matching physical MXU cascade depth.
    pub tree_order: crate::types::AccumulationTreeOrder,
}

/// Strongly-typed operation attributes attached to a [`TpuInstructionBundle`].
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct InstructionAttrs {
    /// Contracting dimensions of the left-hand operand in `dot_general`.
    pub dot_lhs_contracting_dims: Vec<usize>,
    /// Contracting dimensions of the right-hand operand in `dot_general`.
    pub dot_rhs_contracting_dims: Vec<usize>,
    /// Batching dimensions of the left-hand operand in `dot_general`.
    pub dot_lhs_batch_dims: Vec<usize>,
    /// Batching dimensions of the right-hand operand in `dot_general`.
    pub dot_rhs_batch_dims: Vec<usize>,
    /// Axis permutation for `transpose`.
    pub permutation: Vec<usize>,
    /// Source-to-target axis mapping for `broadcast_in_dim`.
    pub broadcast_dims: Vec<usize>,
    /// Inclusive start indices per axis for `slice`.
    pub slice_starts: Vec<usize>,
    /// Exclusive limit indices per axis for `slice`.
    pub slice_limits: Vec<usize>,
    /// Step strides per axis for `slice`.
    pub slice_strides: Vec<usize>,
    /// Low-edge padding elements per axis for `pad` (`edge_padding_low`).
    pub pad_edge_low: Vec<usize>,
    /// High-edge padding elements per axis for `pad` (`edge_padding_high`).
    pub pad_edge_high: Vec<usize>,
    /// Interior padding elements between adjacent elements per axis for `pad` (`interior_padding`).
    pub pad_interior: Vec<usize>,
    /// Axes reduced by `reduce_sum`, `reduce_max`, or `reduce_min`.
    pub reduce_dims: Vec<usize>,
    /// Axis along which operands are joined in `concatenate`.
    pub concat_dim: usize,
    /// Axis along which index values increase in `iota`.
    pub iota_dim: usize,
    /// Raw packed bytes for `constant` literals.
    pub constant_bytes: Vec<u8>,
    /// Sliding window dimensions per spatial axis for `convolution` and `reduce_window`.
    pub window_dims: Vec<usize>,
    /// Sliding window strides per spatial axis for `convolution` and `reduce_window`.
    pub window_strides: Vec<usize>,
    /// Comparison direction string (`"EQ"`, `"LT"`, `"GT"`, etc.) for comparison ops.
    pub comparison_direction: String,
    /// Target symbol name for `custom_call` instructions.
    pub custom_call_target: String,
    /// Optional fused epilogue opcode packed into the same VLIW instruction bundle.
    pub fused_epilogue_op: Option<TpuOpCode>,
    /// Optional explicit input operand shapes for shape-aware execution.
    pub input_shapes: Vec<Shape>,
    /// Optional explicit output shape produced by this instruction bundle.
    pub output_shape: Option<Shape>,
    /// Lowered sub-computation instruction bundle lists (`condition`, `body`, `true_branch`, `false_branch`, `called_func`).
    pub sub_computations: Vec<Vec<TpuInstructionBundle>>,
    /// Tuple element index for `GetTupleElement` (`0`-based).
    pub tuple_index: usize,
    /// Reduction / collective combiner operation (`Sum`, `Product`, `Min`, `Max`).
    pub reduce_op_kind: crate::types::CollectiveReductionOp,
    /// Feature / channel dimension index for `BatchNorm*` and `Fft` operations.
    pub feature_index: usize,
    /// Optional GSPMD / Shardy (`sdy`) sharding annotation string (e.g., `"{devices=[2,2]0,1,2,3}"` or `"x"`).
    pub sharding_spec: String,
    /// Index vector axis in `start_indices` for `gather` (`index_vector_dim`).
    pub gather_index_vector_dim: usize,
    /// Per-axis slice extents extracted by `gather` (`slice_sizes`).
    pub gather_slice_sizes: Vec<usize>,
    /// Operand axes collapsed after slicing in `gather` (`collapsed_slice_dims`).
    pub collapsed_slice_dims: Vec<usize>,
    /// Output axes corresponding to non-collapsed slice dimensions in `gather` (`offset_dims`).
    pub gather_offset_dims: Vec<usize>,
    /// Map from index vector component to operand dimension in `gather` (`start_index_map`).
    pub gather_start_index_map: Vec<usize>,
    /// Operand batching dimensions in `gather` (`operand_batching_dims`).
    pub gather_operand_batching_dims: Vec<usize>,
    /// Start indices batching dimensions in `gather` (`start_indices_batching_dims`).
    pub gather_start_indices_batching_dims: Vec<usize>,
    /// Update window axes in `updates` for `scatter` (`update_window_dims`).
    pub scatter_update_window_dims: Vec<usize>,
    /// Operand axes omitted from `updates` window dimensions in `scatter` (`inserted_window_dims`).
    pub scatter_inserted_window_dims: Vec<usize>,
    /// Map from scatter index vector component to operand dimension in `scatter` (`scatter_dims_to_operand_dims`).
    pub scatter_dims_to_operand_dims: Vec<usize>,
    /// Input batching dimensions in `scatter` (`input_batching_dims`).
    pub scatter_input_batching_dims: Vec<usize>,
    /// Scatter indices batching dimensions in `scatter` (`scatter_indices_batching_dims`).
    pub scatter_indices_batching_dims: Vec<usize>,
    /// Index vector axis in `scatter_indices` for `scatter` (`index_vector_dim`).
    pub scatter_index_vector_dim: usize,
    /// LHS base dilation factors per spatial dimension in `convolution`.
    pub lhs_dilation: Vec<usize>,
    /// RHS window dilation factors per spatial dimension in `convolution`.
    pub rhs_dilation: Vec<usize>,
    /// Number of feature groups in `convolution` (`feature_group_count`, default `1`).
    pub feature_group_count: usize,
    /// Number of batch groups in `convolution` (`batch_group_count`, default `1`).
    pub batch_group_count: usize,
    /// Replica group participant IDs for collective operations (`AllReduce`, `AllGather`, `ReduceScatter`, `AllToAll`).
    pub replica_groups: Vec<Vec<usize>>,
    /// Source-to-target replica pairs `(src, dst)` for `CollectivePermute`.
    pub source_target_pairs: Vec<(usize, usize)>,
    /// Optional explicit convolution `[in_batch, in_feat, ker_in_feat, ker_out_feat, out_batch, out_feat]` dimension numbers.
    pub conv_dim_numbers: Option<[usize; 6]>,
    /// Input spatial dimension indices in `convolution`.
    pub conv_input_spatial_dims: Vec<usize>,
    /// Kernel spatial dimension indices in `convolution`.
    pub conv_kernel_spatial_dims: Vec<usize>,
    /// Output spatial dimension indices in `convolution`.
    pub conv_output_spatial_dims: Vec<usize>,
    /// Register slot indices holding mutable loop state across iterations of a structured `While`.
    pub while_state_slots: Vec<usize>,
    /// Register slot index holding the boolean loop-continuation scalar of a structured `While` condition region.
    pub while_cond_slot: Option<usize>,
    /// Register slot indices produced by the body region `return` of a structured `While`.
    pub while_body_slots: Vec<usize>,
    /// Per-branch `return` register slot vectors for a structured `Conditional` (`stablehlo.case` / `stablehlo.if`).
    pub branch_output_slots: Vec<Vec<usize>>,
    /// Destination register slot indices receiving the selected branch results of a structured `Conditional`.
    pub conditional_result_slots: Vec<usize>,
    /// True when `Conditional` selector is an integer branch index (`stablehlo.case`) rather than `i1` predicate (`stablehlo.if`).
    pub conditional_is_indexed: bool,
    /// Host-transfer channel identifier for `Send` / `Recv` (`jax.pure_callback`).
    pub send_recv_channel_id: i64,
    /// Companion output shapes for variadic multi-result instructions (`Sort`, `TopK`, variadic `Reduce`) written to `output_slot + 1 + idx`.
    pub extra_output_shapes: Vec<Shape>,
    /// True when `Scatter`'s update computation region overwrites target cells (`return %arg1`) rather than combining (`add`/`mul`/`max`/`min`).
    pub scatter_overwrite: bool,
    /// Optional fused counter-based PRNG and distribution epilogue descriptor for [`TpuOpCode::Threefry2x32Fused`].
    pub prng_fusion: Option<RngDistributionFusionAttr>,
    /// Counter-pair and output-word combination mode (`PlanarConcat` vs. `PartitionableXor`) for [`TpuOpCode::Threefry2x32Fused`].
    pub prng_stream_mode: ThreefryStreamCombineMode,
    /// Optional multi-hop register-resident elementwise / epilogue DAG for [`TpuOpCode::FusedElementwise`] and [`TpuOpCode::DotGeneralF32`].
    pub fused_dag: Option<FusedElementwiseDag>,
    /// Contraction rounding and accumulation mode (`DEFAULT` BF16, `HIGH` 3-pass BF16, `HIGHEST` F32, or `EXACT_F64`).
    pub precision_mode: crate::types::PrecisionMode,
    /// Selector for fused producer `Convert(BF16 | F32 -> F8E4M3FN)` quantization on `DotGeneralF32`.
    pub dot_fp8_quantize: DotFp8QuantizeOperands,
    /// Upstream narrow-precision or master-weight `Convert` folded into `DotGeneralF32` LHS panel packing.
    pub lhs_cast_fold: crate::types::DotOperandCastFoldKind,
    /// Upstream narrow-precision or master-weight `Convert` folded into `DotGeneralF32` RHS panel packing.
    pub rhs_cast_fold: crate::types::DotOperandCastFoldKind,
    /// Optional fused tiled online-softmax `FlashAttention` descriptor for [`TpuOpCode::FlashAttentionFused`].
    pub flash_attention: Option<FlashAttentionFusionAttr>,
    /// Optional targeted diagonal contraction descriptor for [`TpuOpCode::SlicedDiagonalDot`].
    pub sliced_diagonal_dot: Option<SlicedDiagonalDotAttr>,
    /// Optional fused `SparseCore` large-table embedding scatter-update descriptor for [`TpuOpCode::SparseCoreEmbeddingUpdateFused`].
    pub sparsecore_embedding_update: Option<Box<SparseCoreEmbeddingUpdateAttr>>,
    /// Optional canonical `stablehlo.sort` comparator direction recognized at parse time.
    pub sort_comparator: Option<SortComparatorKind>,
    /// Optional ref-counted zero-copy tensor constant slab (`>= 4 KiB`) avoiding heap copies and `Vec<f64>` unpacking.
    pub constant_slab: Option<super::ast::AlignedTensorSlab>,
    /// Optional shared-`dY` fused dual-gradient backward contraction descriptor (`dX` + `dW`).
    pub dual_gemm_backward: Option<DualGemmBackwardAttrs>,
    /// Optional `TPU7x` (`Ironwood`) block-scaled `FP4`/`MXFP8` + `F8E8M0FNU` contraction descriptor.
    pub ironwood_mx_dot: Option<IronwoodMxBlockScaledDotAttrs>,
}

/// `TPU7x` (`Ironwood`) block-scaled `FP4` (`F4E2M1FN`) / `MXFP8` (`F8E4M3FN` | `F8E5M2`) + `F8E8M0FNU` shared-exponent contraction descriptor attached to
///
/// [`TpuOpCode::DotGeneralF32`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IronwoodMxBlockScaledDotAttrs {
    /// Left-hand low-precision payload [`crate::types::ElementType`] (`F4E2M1Fn`, `F8E4M3Fn`, or `F8E5M2`).
    pub lhs_payload_dtype: crate::types::ElementType,
    /// Right-hand low-precision payload [`crate::types::ElementType`] (`F4E2M1Fn`, `F8E4M3Fn`, or `F8E5M2`).
    pub rhs_payload_dtype: crate::types::ElementType,
    /// Shared block-exponent granularity (`32` or `64`).
    pub block_size: crate::types::MxScalingBlockSize,
    /// Number of contraction rows `M`.
    pub rows_m: usize,
    /// Shared contraction depth `K` (divisible by `block_size`).
    pub inner_k: usize,
    /// Number of contraction columns `N`.
    pub cols_n: usize,
}

/// Fused shared-`dY` dual-gradient backward GEMM descriptor attached to [`TpuOpCode::DotGeneralF32`]
/// (`DualGemmBackwardAttrs`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DualGemmBackwardAttrs {
    /// Backward contraction fusion mode (`ActivationAndWeightGrad`, `TransposedRhsWeightOnly`, or `GqaKvHeadGradReduction`).
    pub kind: crate::types::DualGemmBackwardKind,
    /// Companion register slot receiving `dW = X^T @ dY` when `kind == ActivationAndWeightGrad`.
    pub dw_output_slot: usize,
    /// Whether layer `l` `dW` `AllReduce` overlaps asynchronously (`HardwareAsyncDmaRing`) with layer `l - 1` compute.
    pub async_dw_all_reduce_overlap: bool,
}

impl InstructionAttrs {
    /// Returns the raw little-endian constant byte slice from [`Self::constant_slab`] when present,
    /// or [`Self::constant_bytes`] otherwise.
    #[inline]
    #[must_use]
    pub fn constant_payload(&self) -> &[u8] {
        self.constant_slab
            .as_deref()
            .unwrap_or(self.constant_bytes.as_slice())
    }

    /// Returns `true` when either [`Self::constant_slab`] or [`Self::constant_bytes`] is non-empty.
    #[inline]
    #[must_use]
    pub fn has_constant_payload(&self) -> bool {
        !self.constant_payload().is_empty()
    }
}

/// Fused `SparseCore` large-table (`rows >= 4,096`) embedding scatter-update + optional probed-row gather/slice descriptor attached to
///
/// [`TpuOpCode::SparseCoreEmbeddingUpdateFused`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SparseCoreEmbeddingUpdateAttr {
    /// Total vocabulary row count `V` of the 2D embedding table `[V, D]`.
    pub table_rows: usize,
    /// Embedding feature dimension `D` per row.
    pub feature_width: usize,
    /// True when the scatter update computation overwrites target cells rather than accumulating.
    pub scatter_overwrite: bool,
    /// True when `table_next` is not live-out and was fused with a downstream `gather(table_next, probe_ids)` (`[..col_limit]`).
    pub has_probe_gather: bool,
    /// Starting feature column index (`0` when unsliced).
    pub probe_col_start: usize,
    /// Exclusive upper feature column bound (`<= feature_width`).
    pub probe_col_limit: usize,
    /// Feature column stride (`>= 1`).
    pub probe_col_stride: usize,
}

/// Operand source kind feeding a [`FusedMicroInstruction`] inside a [`FusedElementwiseDag`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FusedOperandSource {
    /// External input operand `operand_slots[idx]` of the enclosing [`TpuInstructionBundle`].
    ExternalInput(u16),
    /// Local strip-mined scratch register `local_regs[idx]` written by an earlier [`FusedMicroInstruction`].
    LocalReg(u16),
    /// Pre-unpacked IEEE-754 `f32` scalar splat constant (`f32::from_bits(bits)`).
    InlineConstF32(u32),
}

impl FusedOperandSource {
    /// Constructs an [`FusedOperandSource::InlineConstF32`] from an `f32` scalar constant.
    ///
    /// # Arguments
    ///
    /// * `val` - Compile-time `f32` scalar constant value.
    #[inline]
    #[must_use]
    pub const fn from_const_f32(val: f32) -> Self {
        Self::InlineConstF32(val.to_bits())
    }
}

/// Strided broadcast addressing `(repeat_inner, mod_len)` mapping linear output index `idx` to external operand index `(idx / repeat_inner) % mod_len` inside a
///
/// [`FusedElementwiseDag`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FusedExternalInputStride {
    /// Contiguous inner repeat count (`1` for contiguous `[N]` or column-tiled `[1, C]`; `C` for row-broadcast `[R, 1] -> [R, C]`).
    pub repeat_inner: usize,
    /// Source element count modulo divisor (`1` for scalar splat; `R` for `[R, 1]`; `C` for `[1, C]`; `N` for full `[N]`).
    pub mod_len: usize,
}

impl FusedExternalInputStride {
    /// Identity 1-to-1 contiguous addressing for an external input of `elem_len` elements.
    ///
    /// # Arguments
    ///
    /// * `elem_len` - Source and output element count.
    #[inline]
    #[must_use]
    pub const fn contiguous(elem_len: usize) -> Self {
        Self {
            repeat_inner: 1,
            mod_len: if elem_len == 0 { 1 } else { elem_len },
        }
    }

    /// Scalar splat addressing for a 1-element external operand broadcast across `output_elems`.
    ///
    /// # Arguments
    ///
    /// * `output_elems` - Destination fused region element count.
    #[inline]
    #[must_use]
    pub const fn scalar(output_elems: usize) -> Self {
        Self {
            repeat_inner: if output_elems == 0 { 1 } else { output_elems },
            mod_len: 1,
        }
    }
}

/// Single register-resident micro-instruction inside a [`FusedElementwiseDag`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FusedMicroInstruction {
    /// Elementwise [`TpuOpCode`] executed by this micro-instruction.
    pub opcode: TpuOpCode,
    /// Destination local `4096`-element strip register index (`0..num_local_regs`).
    pub dst_reg: u16,
    /// Primary operand source (`src0`).
    pub src0: FusedOperandSource,
    /// Secondary operand source (`src1`; unused for unary ops).
    pub src1: FusedOperandSource,
    /// Ternary operand source (`src2`; used by `Select` and `Clamp`).
    pub src2: FusedOperandSource,
    /// Encoded comparison direction (`0 = EQ`, `1 = NE`, `2 = LT`, `3 = LE`, `4 = GT`, `5 = GE`) for `Compare*`.
    pub cmp_dir: u8,
}

/// Fused multi-hop elementwise, reduction-epilogue,
///
/// or `DotGeneral` epilogue DAG (`FusedElementwiseDag`) evaluated in `4096`-element L1-cache strip-mined chunks with zero intermediate heap allocations.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FusedElementwiseDag {
    /// Semantic fusion classification (`LoopElementwise`, `InputReduction`, `OutputDotEpilogue`, etc.).
    pub kind: crate::types::FusionKind,
    /// Deterministic fusion region identifier.
    pub region_id: crate::types::FusionRegionId,
    /// Total number of `f32` elements produced by this fused region.
    pub output_elems: usize,
    /// Number of local `4096`-element `f32` strip registers required (`>= 1`).
    pub num_local_regs: u16,
    /// Local strip register index holding the final output of the DAG.
    pub output_reg: u16,
    /// Per-external-operand broadcast stride descriptors aligned with `ExternalInput(i)`.
    pub external_strides: Vec<FusedExternalInputStride>,
    /// Topologically sorted micro-instructions executed per `4096`-element strip.
    pub ops: Vec<FusedMicroInstruction>,
}

/// Lowered VLIW hardware instruction bundle targeting a TPU `TensorCore`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TpuInstructionBundle {
    /// Bundle slot index in the program counter sequence.
    pub pc_offset: u32,
    /// Primary operation executed by the Scalar/Vector/Matrix unit.
    pub opcode: TpuOpCode,
    /// Source register / buffer slot indices.
    pub operand_slots: Vec<usize>,
    /// Destination register / buffer slot index.
    pub output_slot: usize,
    /// `SyncFlag` ID incremented upon bundle completion.
    pub sync_flag_id: u32,
    /// Parsed operation attributes and shape metadata.
    pub attrs: InstructionAttrs,
}

#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    //! Unit tests for [`DotFp8QuantizeOperands`] operand flags and transitions.
    #[allow(clippy::wildcard_imports)]
    use super::*;

    /// Verifies all operand combinations and transitions on [`DotFp8QuantizeOperands`].
    #[test]
    fn test_dot_fp8_quantize_operands_methods() {
        assert!(!DotFp8QuantizeOperands::None.lhs());
        assert!(!DotFp8QuantizeOperands::None.rhs());
        assert!(!DotFp8QuantizeOperands::None.any());
        assert_eq!(
            DotFp8QuantizeOperands::None.with_lhs(),
            DotFp8QuantizeOperands::LhsOnly
        );
        assert_eq!(
            DotFp8QuantizeOperands::LhsOnly.with_lhs(),
            DotFp8QuantizeOperands::LhsOnly
        );
        assert_eq!(
            DotFp8QuantizeOperands::RhsOnly.with_lhs(),
            DotFp8QuantizeOperands::Both
        );
        assert_eq!(
            DotFp8QuantizeOperands::Both.with_lhs(),
            DotFp8QuantizeOperands::Both
        );
        assert_eq!(
            DotFp8QuantizeOperands::None.with_rhs(),
            DotFp8QuantizeOperands::RhsOnly
        );
        assert_eq!(
            DotFp8QuantizeOperands::RhsOnly.with_rhs(),
            DotFp8QuantizeOperands::RhsOnly
        );
        assert_eq!(
            DotFp8QuantizeOperands::LhsOnly.with_rhs(),
            DotFp8QuantizeOperands::Both
        );
        assert_eq!(
            DotFp8QuantizeOperands::Both.with_rhs(),
            DotFp8QuantizeOperands::Both
        );
        assert!(DotFp8QuantizeOperands::LhsOnly.lhs());
        assert!(!DotFp8QuantizeOperands::LhsOnly.rhs());
        assert!(!DotFp8QuantizeOperands::RhsOnly.lhs());
        assert!(DotFp8QuantizeOperands::RhsOnly.rhs());
        assert!(DotFp8QuantizeOperands::Both.lhs());
        assert!(DotFp8QuantizeOperands::Both.rhs());
        assert!(DotFp8QuantizeOperands::Both.any());
        assert!(!SortComparatorKind::AscendingTotalOrder.is_descending());
        assert!(SortComparatorKind::DescendingTotalOrder.is_descending());
        assert!(!ThreefryStreamCombineMode::default().is_partitionable_xor());
        assert!(ThreefryStreamCombineMode::PartitionableXor.is_partitionable_xor());
    }
}
