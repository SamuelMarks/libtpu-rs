/**
 * @file libtpu.hpp
 * @brief Strongly-typed, zero-exception C++20 RAII wrapper over `libtpu.h`.
 */

#ifndef LIBTPU_HPP_
#define LIBTPU_HPP_

#include "libtpu.h"
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <vector>

/**
 * @namespace libtpu
 * @brief Root C++20 namespace for strongly-typed `libtpu-rs` RAII classes.
 */
namespace libtpu {

/** @brief Compile-time semantic release version string (`"0.0.55"`). */
inline constexpr std::string_view VERSION = LIBTPU_VERSION_STRING;

/**
 * @brief Returns the runtime semantic release version string (`"0.0.55"`) of
 * the linked `libtpu-rs` binary (`libtpu_rs_version`).
 * @return `"0.0.55"` string view.
 */
[[nodiscard]] std::string_view version() noexcept;

/**
 * @brief Strongly-typed PJRT status code enumeration (`PJRT_Error_Code`).
 */
enum class ErrorCode : int32_t {
  /** @brief Operation succeeded (`0`). */
  Ok = 0,
  /** @brief Operation was cancelled (`1`). */
  Cancelled = 1,
  /** @brief Unknown error (`2`). */
  Unknown = 2,
  /** @brief Invalid argument (`3`). */
  InvalidArgument = 3,
  /** @brief Deadline exceeded (`4`). */
  DeadlineExceeded = 4,
  /** @brief Requested entity not found (`5`). */
  NotFound = 5,
  /** @brief Entity already exists (`6`). */
  AlreadyExists = 6,
  /** @brief Permission denied (`7`). */
  PermissionDenied = 7,
  /** @brief Resource exhausted (`8`). */
  ResourceExhausted = 8,
  /** @brief Failed precondition (`9`). */
  FailedPrecondition = 9,
  /** @brief Operation aborted (`10`). */
  Aborted = 10,
  /** @brief Out of range (`11`). */
  OutOfRange = 11,
  /** @brief Unimplemented operation (`12`). */
  Unimplemented = 12,
  /** @brief Internal runtime error (`13`). */
  Internal = 13,
  /** @brief Service or device unavailable (`14`). */
  Unavailable = 14,
  /** @brief Unrecoverable data loss (`15`). */
  DataLoss = 15,
  /** @brief Unauthenticated request (`16`). */
  Unauthenticated = 16,
};

/**
 * @brief Real-silicon `LibTpuError` variant discriminant classified by
 * `Status::silicon_error_kind()`.
 */
enum class SiliconErrorKind : uint8_t {
  /** @brief Status is OK or a non-silicon runtime/validation error (`0`). */
  None = 0,
  /** @brief `LibTpuError::VfioContainerAttachError` (`1`). */
  VfioContainerAttach = 1,
  /** @brief `LibTpuError::VfioRegionMapError` (`2`). */
  VfioRegionMap = 2,
  /** @brief `LibTpuError::PhysicalHibBringUpError` (`3`). */
  PhysicalHibBringUp = 3,
  /** @brief `LibTpuError::PhysicalHbmDmaEngineError` (`4`). */
  PhysicalHbmDmaEngine = 4,
  /** @brief `LibTpuError::DeepseaHardwareIsaEncodeError` (`5`). */
  DeepseaHardwareIsaEncode = 5,
  /** @brief `LibTpuError::ExecutableRelocationSegmentError` (`6`). */
  ExecutableRelocationSegment = 6,
  /** @brief `LibTpuError::HardwareAsicTrapError` (`7`). */
  HardwareAsicTrap = 7,
  /** @brief `LibTpuError::PhysicalIciFabricError` (`8`). */
  PhysicalIciFabric = 8,
};

/**
 * @brief Runtime execution backend provenance reported by
 * `Client::execution_backend()`.
 */
enum class ExecutionBackend : uint8_t {
  /** @brief Client is uninitialized or null (`0`). */
  Unknown = 0,
  /** @brief Bound directly to physical Cloud TPU `PCIe` (`0x1ae0`) silicon
   * (`1`). */
  PhysicalTpuSilicon = 1,
  /** @brief Bound to the offline virtual software emulator (`2`). */
  VirtualEmulator = 2,
  /** @brief Bound to the cross-platform `wgpu` / Browser `WebGPU` + `WGSL`
   * compute backend (`3`). */
  WebGpuWgsl = 3,
};

/**
 * @brief Physical Linux `PCIe` character-device attachment state reported by
 * `Client::pci_attachment()`, orthogonal to `ComputeProvenance`.
 */
enum class PciAttachment : uint8_t {
  /** @brief No physical Cloud TPU `PCIe` (`0x1ae0`) character device is
   * attached (`0`). */
  OfflineUnattached = 0,
  /** @brief Attached to Linux `vfio-pci` (`/dev/vfio/vfio` +
   * `/dev/vfio/<group>`) (`1`). */
  LinuxVfioPci = 1,
  /** @brief Attached to Linux `gasket` (`/dev/accel0..N`) (`2`). */
  LinuxGasketAccel = 2,
};

/**
 * @brief Truthful tensor compute execution provenance reported by
 * `Client::compute_provenance()`.
 */
enum class ComputeProvenance : uint8_t {
  /** @brief Tensor compute executes on the multi-core host CPU SIMD runtime
   * (`0`). */
  HostCpuSimdRuntime = 0,
  /** @brief Tensor compute executes on `wgpu` / Browser `WebGPU` (`WGSL`)
   * compute shaders (`1`). */
  WgpuComputeShader = 1,
  /** @brief Tensor compute is delegated to an external binary PJRT plugin via
   * `PJRT_TPU_LIBRARY_PATH` (`2`). */
  ExternalPjrtPluginProxy = 2,
  /** @brief Tensor compute executes directly on physical Cloud TPU
   * `TensorCore`/`MXU` silicon (`3`). */
  PhysicalAsicTensorCore = 3,
};

/**
 * @brief Strongly-typed tensor element type enumeration matching all 29
 * `PJRT_Buffer_Type` variants.
 */
enum class DataType : int32_t {
  /** @brief Invalid / unspecified element type (`0`). */
  Invalid = 0,
  /** @brief Boolean predicate (`1`). */
  Pred = 1,
  /** @brief 8-bit signed integer (`2`). */
  S8 = 2,
  /** @brief 16-bit signed integer (`3`). */
  S16 = 3,
  /** @brief 32-bit signed integer (`4`). */
  S32 = 4,
  /** @brief 64-bit signed integer (`5`). */
  S64 = 5,
  /** @brief 8-bit unsigned integer (`6`). */
  U8 = 6,
  /** @brief 16-bit unsigned integer (`7`). */
  U16 = 7,
  /** @brief 32-bit unsigned integer (`8`). */
  U32 = 8,
  /** @brief 64-bit unsigned integer (`9`). */
  U64 = 9,
  /** @brief 16-bit IEEE floating-point (`10`). */
  F16 = 10,
  /** @brief 32-bit IEEE floating-point (`11`). */
  F32 = 11,
  /** @brief 64-bit IEEE floating-point (`12`). */
  F64 = 12,
  /** @brief 16-bit brain floating-point (`13`). */
  Bf16 = 13,
  /** @brief 64-bit complex floating-point (`14`). */
  C64 = 14,
  /** @brief 128-bit complex floating-point (`15`). */
  C128 = 15,
  /** @brief 8-bit floating-point E5M2 (`16`). */
  F8E5M2 = 16,
  /** @brief 8-bit floating-point E4M3FN (`17`). */
  F8E4M3Fn = 17,
  /** @brief 8-bit floating-point E4M3B11FNUZ (`18`). */
  F8E4M3B11Fnuz = 18,
  /** @brief 8-bit floating-point E5M2FNUZ (`19`). */
  F8E5M2Fnuz = 19,
  /** @brief 8-bit floating-point E4M3FNUZ (`20`). */
  F8E4M3Fnuz = 20,
  /** @brief 4-bit signed integer (`21`). */
  S4 = 21,
  /** @brief 4-bit unsigned integer (`22`). */
  U4 = 22,
  /** @brief Ordering token (`23`). */
  Token = 23,
  /** @brief 2-bit signed integer (`24`). */
  S2 = 24,
  /** @brief 2-bit unsigned integer (`25`). */
  U2 = 25,
  /** @brief 4-bit floating-point E2M1FN (`26`). */
  F4E2M1Fn = 26,
  /** @brief 8-bit block exponent E8M0FNU (`27`). */
  F8E8M0Fnu = 27,
  /** @brief Tuple composite type (`28`). */
  Tuple = 28,
};

/**
 * @brief Strongly-typed Cloud TPU generation enumeration matching
 * `TpuVersionEnum`.
 */
enum class TpuVersion : int32_t {
  /** @brief Unspecified TPU generation (`0`). */
  Unspecified = 0,
  /** @brief Cloud TPU v2 (`Jellyfish`, `2`). */
  V2 = 2,
  /** @brief Cloud TPU v3 (`Dragonfish`, `3`). */
  V3 = 3,
  /** @brief Cloud TPU v4 (`Pufferfish`, `4`). */
  V4 = 4,
  /** @brief Cloud TPU v5e (`Viperfish Lite`, `5`). */
  V5e = 5,
  /** @brief Cloud TPU v5p (`Viperfish`, `6`). */
  V5p = 6,
  /** @brief Cloud TPU v6e (`Ghostfish` / Trillium, `7`). */
  V6e = 7,
  /** @brief Cloud TPU7x (`Ironwood`, `8`). */
  V7x = 8,
  /** @brief Cloud TPU v4 Lite (`Pufferfish Lite`, `9`). */
  V4Lite = 9,
};

/**
 * @brief Zero-exception RAII status wrapper over `LibTpuCStatus`.
 */
class [[nodiscard]] Status {
public:
  /**
   * @brief Constructs a `Status` taking ownership of a raw `LibTpuCStatus` and
   * an optional diagnostic message string.
   * @param raw Raw `LibTpuCStatus` returned from the C FFI.
   * @param msg_str Diagnostic message string (defaults to `""`).
   */
  explicit Status(LibTpuCStatus raw, std::string msg_str = "") noexcept;

  /**
   * @brief Destroys the `Status` and frees any owned error message.
   */
  ~Status() noexcept;

  /**
   * @brief Deleted copy constructor to enforce unique ownership of the C
   * message buffer.
   * @param other Other status instance.
   */
  Status(const Status &other) = delete;

  /**
   * @brief Deleted copy assignment operator.
   * @param other Other status instance.
   * @return Reference to this status.
   */
  Status &operator=(const Status &other) = delete;

  /**
   * @brief Move constructor transferring ownership of the underlying
   * `LibTpuCStatus`.
   * @param other Rvalue status to move from.
   */
  Status(Status &&other) noexcept;

  /**
   * @brief Move assignment operator transferring ownership of the underlying
   * `LibTpuCStatus`.
   * @param other Rvalue status to move from.
   * @return Reference to this status.
   */
  Status &operator=(Status &&other) noexcept;

  /**
   * @brief Returns `true` if the operation succeeded (`code == 0`).
   * @return `true` when OK, `false` otherwise.
   */
  [[nodiscard]] bool is_ok() const noexcept;

  /**
   * @brief Returns the raw integer status code.
   * @return 32-bit signed status code.
   */
  [[nodiscard]] int32_t code() const noexcept;

  /**
   * @brief Returns the strongly-typed `ErrorCode` (`0..=16`, or
   * `ErrorCode::Unknown` if outside `0..=16`).
   * @return Strongly-typed `ErrorCode` discriminant.
   */
  [[nodiscard]] ErrorCode error_code() const noexcept;

  /**
   * @brief Returns the null-terminated error message string (or `""` if OK).
   * @return Pointer to null-terminated UTF-8 string.
   */
  [[nodiscard]] const char *message() const noexcept;

  /**
   * @brief Classifies this `Status` into one of the 8 real-silicon
   * `LibTpuError` variants (or `SiliconErrorKind::None`).
   * @return Matched `SiliconErrorKind` discriminant.
   */
  [[nodiscard]] SiliconErrorKind silicon_error_kind() const noexcept;

private:
  /** @brief Underlying C status struct. */
  LibTpuCStatus raw_;
  /** @brief Owned diagnostic message string of arbitrary length. */
  std::string msg_str_;
};

/**
 * @brief Zero-exception monadic value-or-status container (`Result<T>`) for
 * C++20 callers.
 * @tparam T Contained value type.
 */
template <typename T> class [[nodiscard]] Result {
public:
  /**
   * @brief Constructs a successful `Result<T>` holding `value`.
   * @param value Contained success value.
   */
  explicit Result(T value) noexcept
      : status_(LibTpuCStatus{0, nullptr}, ""),
        value_(static_cast<T &&>(value)) {}

  /**
   * @brief Constructs a failed `Result<T>` holding `status` and a default `T`.
   * @param status Non-OK `Status` instance.
   */
  explicit Result(Status &&status) noexcept
      : status_(static_cast<Status &&>(status)), value_{} {}

  /**
   * @brief Deleted copy constructor.
   * @param other Other result instance.
   */
  Result(const Result &other) = delete;

  /**
   * @brief Deleted copy assignment operator.
   * @param other Other result instance.
   * @return Reference to this result.
   */
  Result &operator=(const Result &other) = delete;

  /**
   * @brief Move constructor transferring `status_` and `value_`.
   * @param other Rvalue `Result<T>` to move from.
   */
  Result(Result &&other) noexcept
      : status_(static_cast<Status &&>(other.status_)),
        value_(static_cast<T &&>(other.value_)) {}

  /**
   * @brief Move assignment operator transferring `status_` and `value_`.
   * @param other Rvalue `Result<T>` to move from.
   * @return Reference to this result.
   */
  Result &operator=(Result &&other) noexcept {
    status_ = static_cast<Status &&>(other.status_);
    value_ = static_cast<T &&>(other.value_);
    return *this;
  }

  /**
   * @brief Returns `true` if the contained `Status` is `OK` (`code == 0`).
   * @return `true` on success, `false` on error.
   */
  [[nodiscard]] bool is_ok() const noexcept { return status_.is_ok(); }

  /**
   * @brief Returns a const reference to the underlying `Status`.
   * @return Const reference to `Status`.
   */
  [[nodiscard]] const Status &status() const noexcept { return status_; }

  /**
   * @brief Returns a const reference to the contained value `T`.
   * @return Const reference to `value_`.
   */
  [[nodiscard]] const T &value() const noexcept { return value_; }

  /**
   * @brief Extracts the contained value `T` by rvalue move (`take_value`).
   * @return Rvalue reference to `value_`.
   */
  [[nodiscard]] T &&take_value() noexcept { return static_cast<T &&>(value_); }

  /**
   * @brief Returns `value_` when `is_ok()` is `true`, otherwise returns
   * `fallback`.
   * @param fallback Fallback value returned when `!is_ok()`.
   * @return Contained value or `fallback`.
   */
  [[nodiscard]] T value_or(T fallback) const noexcept {
    if (status_.is_ok()) {
      return value_;
    }
    return fallback;
  }

  /**
   * @brief Transforms the contained value via `fn(value_)` when `is_ok()`, or
   * propagates the failure `Status` without exceptions.
   * @tparam Fn Callable `U(const T&)`.
   * @param fn Mapping function invoked on `value_` when `is_ok()`.
   * @return `Result<decltype(fn(value_))>` holding mapped value or propagated
   * error `Status`.
   */
  template <typename Fn>
  [[nodiscard]] auto map(Fn &&fn) const noexcept
      -> Result<decltype(fn(this->value()))> {
    using OutT = decltype(fn(this->value()));
    if (status_.is_ok()) {
      return Result<OutT>(fn(value_));
    }
    return Result<OutT>(
        Status(LibTpuCStatus{status_.code(), nullptr}, status_.message()));
  }

  /**
   * @brief Chains a fallible computation `fn(value_) -> Result<U>` when
   * `is_ok()`, or propagates the failure `Status` without exceptions.
   * @tparam Fn Callable returning `Result<U>`.
   * @param fn Monadic continuation invoked on `value_` when `is_ok()`.
   * @return Result of `fn(value_)` or propagated failure `Result<U>`.
   */
  template <typename Fn>
  [[nodiscard]] auto and_then(Fn &&fn) const noexcept
      -> decltype(fn(this->value())) {
    using NextRes = decltype(fn(this->value()));
    if (status_.is_ok()) {
      return fn(value_);
    }
    return NextRes(
        Status(LibTpuCStatus{status_.code(), nullptr}, status_.message()));
  }

private:
  /** @brief Underlying operation status. */
  Status status_;
  /** @brief Contained value payload. */
  T value_;
};

/**
 * @brief Multi-chip `.safetensors` / `Orbax` shard placement policy matching
 * `CheckpointShardPlacementSpec` (`CheckpointShardPlacement`).
 */
enum class CheckpointShardPlacement : uint8_t {
  /** @brief Replicate the full tensor identically across all target chips
   * (`0`). */
  ReplicatedAllChips = 0,
  /** @brief Partition contiguous outer rows (`axis = 0`) across target chips
   * (`1`). */
  RowShardedAxis0 = 1,
  /** @brief Partition columns (`axis = 1`) across target chips (`2`). */
  ColumnShardedAxis1 = 2,
};

/**
 * @brief RAII wrapper over `PJRT_Buffer*` representing an on-device HBM tensor.
 */
class Buffer {
public:
  /**
   * @brief Constructs an empty `Buffer` or takes ownership of `handle`.
   * @param handle Raw `PJRT_Buffer*` pointer (defaults to `nullptr`).
   */
  explicit Buffer(PJRT_Buffer *handle = nullptr) noexcept;

  /**
   * @brief Destroys the `Buffer` and releases on-device HBM memory.
   */
  ~Buffer() noexcept;

  /**
   * @brief Deleted copy constructor.
   * @param other Other buffer.
   */
  Buffer(const Buffer &other) = delete;

  /**
   * @brief Deleted copy assignment operator.
   * @param other Other buffer.
   * @return Reference to this buffer.
   */
  Buffer &operator=(const Buffer &other) = delete;

  /**
   * @brief Move constructor transferring ownership of `PJRT_Buffer*`.
   * @param other Rvalue buffer to move from.
   */
  Buffer(Buffer &&other) noexcept;

  /**
   * @brief Move assignment operator transferring ownership of `PJRT_Buffer*`.
   * @param other Rvalue buffer to move from.
   * @return Reference to this buffer.
   */
  Buffer &operator=(Buffer &&other) noexcept;

  /**
   * @brief Copies the on-device buffer bytes into `host_dst`.
   * @param host_dst Destination host byte array.
   * @param len Number of bytes to copy into `host_dst`.
   * @return `Status` indicating success or transfer error.
   */
  [[nodiscard]] Status to_host(uint8_t *host_dst, size_t len) const noexcept;

  /**
   * @brief Copies the on-device buffer bytes into a C++20 `std::span<uint8_t>`.
   * @param host_dst Destination mutable byte span.
   * @return `Status` indicating success or transfer error.
   */
  [[nodiscard]] Status to_host(std::span<uint8_t> host_dst) const noexcept;

  /**
   * @brief Returns the rank (number of dimensions) of this buffer.
   * @return Number of dimensions (`0` for scalars).
   */
  [[nodiscard]] size_t rank() const noexcept;

  /**
   * @brief Returns the extent of dimension `axis`.
   * @param axis Zero-based dimension axis index.
   * @return Dimension extent along `axis`.
   */
  [[nodiscard]] int64_t dimension(size_t axis) const noexcept;

  /**
   * @brief Returns the `DataType` of this buffer.
   * @return Strongly-typed `DataType`.
   */
  [[nodiscard]] DataType element_type() const noexcept;

  /**
   * @brief Returns the number of hardware layout tiles on this buffer via
   * `PJRT_Buffer_GetMemoryLayout`.
   * @return Number of hardware tiles (`1` for standard `(8, 128)` 2D tiling).
   */
  [[nodiscard]] size_t tile_count() const noexcept;

  /**
   * @brief Copies this buffer to `dst_device_id` on `client`.
   * @param client Owning `PJRT_Client*` handle.
   * @param dst_device_id Destination logical TPU device ID.
   * @param out_buffer Output `Buffer` receiving the copied handle.
   * @return `Status` indicating success or failure.
   */
  [[nodiscard]] Status copy_to_device(PJRT_Client *client,
                                      uint32_t dst_device_id,
                                      Buffer *out_buffer) const noexcept;

  /**
   * @brief Returns `true` if this buffer is empty or has been logically deleted
   * (for example, after zero-copy `input_output_alias` buffer donation).
   * @return `true` when deleted or null.
   */
  [[nodiscard]] bool is_deleted() const noexcept;

  /**
   * @brief Returns the underlying raw `const PJRT_Buffer*` pointer.
   * @return Raw `const PJRT_Buffer*` handle.
   */
  [[nodiscard]] const PJRT_Buffer *raw() const noexcept;

  /**
   * @brief Returns the mutable raw `PJRT_Buffer*` pointer for C PJRT APIs that
   * take non-const `PJRT_Buffer*`.
   * @return Mutable raw `PJRT_Buffer*` handle.
   */
  [[nodiscard]] PJRT_Buffer *raw_mut() noexcept;

private:
  /** @brief Owned C buffer handle. */
  PJRT_Buffer *handle_;
};

/**
 * @brief RAII wrapper over `PJRT_LoadedExecutable*`.
 */
class LoadedExecutable {
public:
  /**
   * @brief Constructs an empty `LoadedExecutable` or takes ownership of
   * `handle`.
   * @param handle Raw `PJRT_LoadedExecutable*` pointer (defaults to `nullptr`).
   */
  explicit LoadedExecutable(PJRT_LoadedExecutable *handle = nullptr) noexcept;

  /**
   * @brief Destroys the `LoadedExecutable`.
   */
  ~LoadedExecutable() noexcept;

  /**
   * @brief Deleted copy constructor.
   * @param other Other executable.
   */
  LoadedExecutable(const LoadedExecutable &other) = delete;

  /**
   * @brief Deleted copy assignment operator.
   * @param other Other executable.
   * @return Reference to this executable.
   */
  LoadedExecutable &operator=(const LoadedExecutable &other) = delete;

  /**
   * @brief Move constructor transferring ownership of `PJRT_LoadedExecutable*`.
   * @param other Rvalue executable to move from.
   */
  LoadedExecutable(LoadedExecutable &&other) noexcept;

  /**
   * @brief Move assignment operator transferring ownership of
   * `PJRT_LoadedExecutable*`.
   * @param other Rvalue executable to move from.
   * @return Reference to this executable.
   */
  LoadedExecutable &operator=(LoadedExecutable &&other) noexcept;

  /**
   * @brief Executes this program on `device_id` with two input buffers.
   * @param device_id Target logical TPU device ID.
   * @param input0 First input buffer.
   * @param input1 Second input buffer.
   * @param output_out Output `Buffer` receiving the result tensor.
   * @return `Status` indicating execution success or failure.
   */
  [[nodiscard]] Status execute_binary(uint32_t device_id, const Buffer &input0,
                                      const Buffer &input1,
                                      Buffer *output_out) const noexcept;

  /**
   * @brief Executes this program on `device_id` with arbitrary `num_inputs` and
   * `num_outputs`.
   * @param device_id Target logical TPU device ID.
   * @param inputs Array of input `const PJRT_Buffer*` pointers.
   * @param num_inputs Number of input buffers.
   * @param outputs_out Caller-allocated array of `PJRT_Buffer*` of length
   * `num_outputs`.
   * @param num_outputs Number of output buffer slots in `outputs_out`.
   * @return `Status` indicating execution success or failure.
   */
  [[nodiscard]] Status execute(uint32_t device_id,
                               const PJRT_Buffer *const *inputs,
                               size_t num_inputs, PJRT_Buffer **outputs_out,
                               size_t num_outputs) const noexcept;

  /**
   * @brief Executes this program on `device_id` honoring zero-copy
   * `input_output_alias` buffer donation and `non_donatable_indices` overrides.
   * @param device_id Target logical TPU device ID.
   * @param inputs Span of input `const PJRT_Buffer*` handles.
   * @param non_donatable_indices Span of 0-based input indices excluded from
   * donation.
   * @param outputs_out Span of destination `PJRT_Buffer*` slots.
   * @return `Status` indicating execution or alias-conflict failure.
   */
  [[nodiscard]] Status
  execute_with_options(uint32_t device_id,
                       std::span<const PJRT_Buffer *const> inputs,
                       std::span<const int64_t> non_donatable_indices,
                       std::span<PJRT_Buffer *> outputs_out) const noexcept;

  /**
   * @brief Executes this SPMD program across `num_devices` addressable devices
   * simultaneously via `PJRT_LoadedExecutable_Execute`.
   * @param arg_lists Per-device input `const PJRT_Buffer* const*` arrays of
   * length `num_devices`.
   * @param num_devices Number of participating devices (`>= 1`).
   * @param num_args Number of input buffers per device.
   * @param output_lists Per-device output `PJRT_Buffer** const*` arrays of
   * length `num_devices`.
   * @return `Status` indicating multi-device execution success or failure.
   */
  [[nodiscard]] Status
  execute_sharded(const PJRT_Buffer *const *const *arg_lists,
                  size_t num_devices, size_t num_args,
                  PJRT_Buffer **const *output_lists) const noexcept;

  /**
   * @brief Returns the number of cost-analysis properties exposed by
   * `PJRT_Executable_GetCostAnalysis`.
   * @return Number of `PJRT_NamedValue` cost analysis properties (`>= 3`).
   */
  [[nodiscard]] size_t cost_analysis_property_count() const noexcept;

  /**
   * @brief Serializes this executable into `out_bytes` (or queries byte length
   * when `out_bytes == nullptr`).
   * @param out_bytes Optional destination byte array.
   * @param max_len Capacity of `out_bytes` in bytes.
   * @param out_len Output pointer receiving the total serialized byte count.
   * @return `Status` indicating serialization success or failure.
   */
  [[nodiscard]] Status serialize(uint8_t *out_bytes, size_t max_len,
                                 size_t *out_len) const noexcept;

  /**
   * @brief Copies the 32-character hex fingerprint into `out_buf` and returns
   * its byte length.
   * @param out_buf Optional destination character buffer.
   * @param buf_len Capacity of `out_buf` in bytes.
   * @return Length of the fingerprint in bytes (`32`).
   */
  [[nodiscard]] size_t fingerprint(char *out_buf,
                                   size_t buf_len) const noexcept;

  /**
   * @brief Returns the estimated FLOPs of this executable.
   * @return Estimated floating-point operations.
   */
  [[nodiscard]] float flops() const noexcept;

  /**
   * @brief Returns the number of outputs produced by this executable via
   * `PJRT_Executable_OutputMemoryKinds`.
   * @return Number of output tensors (`>= 1`).
   */
  [[nodiscard]] size_t num_outputs() const noexcept;

  /**
   * @brief Queries the optimized HLO program via
   * `PJRT_Executable_OptimizedProgram` using the two-call buffer sizing
   * protocol.
   * @param out_bytes Destination byte array receiving the optimized program.
   * @param max_len Capacity of `out_bytes` in bytes.
   * @param out_len Output pointer receiving the optimized program byte length.
   * @return `Status` indicating success or failure.
   */
  [[nodiscard]] Status optimized_program(uint8_t *out_bytes, size_t max_len,
                                         size_t *out_len) const noexcept;

  /**
   * @brief Returns the underlying raw `PJRT_LoadedExecutable*` pointer.
   * @return Raw `PJRT_LoadedExecutable*` handle.
   */
  [[nodiscard]] const PJRT_LoadedExecutable *raw() const noexcept;

private:
  /** @brief Owned C loaded executable handle. */
  PJRT_LoadedExecutable *handle_;
};

/**
 * @brief RAII wrapper over `PJRT_Event*` driving asynchronous event readiness
 * and callbacks.
 */
class Event {
public:
  /**
   * @brief Constructs an empty `Event` or takes ownership of `handle`.
   * @param handle Raw `PJRT_Event*` pointer (defaults to `nullptr`).
   */
  explicit Event(PJRT_Event *handle = nullptr) noexcept;

  /**
   * @brief Destroys the `Event` via `PJRT_Event_Destroy`.
   */
  ~Event() noexcept;

  /**
   * @brief Deleted copy constructor.
   * @param other Other event.
   */
  Event(const Event &other) = delete;

  /**
   * @brief Deleted copy assignment operator.
   * @param other Other event.
   * @return Reference to this event.
   */
  Event &operator=(const Event &other) = delete;

  /**
   * @brief Move constructor transferring ownership of `PJRT_Event*`.
   * @param other Rvalue event to move from.
   */
  Event(Event &&other) noexcept;

  /**
   * @brief Move assignment operator transferring ownership of `PJRT_Event*`.
   * @param other Rvalue event to move from.
   * @return Reference to this event.
   */
  Event &operator=(Event &&other) noexcept;

  /**
   * @brief Creates a new pending `Event` via `PJRT_Event_Create`.
   * @param event_out Output `Event` receiving the created handle.
   * @return `Status` indicating success or failure.
   */
  [[nodiscard]] static Status create(Event *event_out) noexcept;

  /**
   * @brief Queries whether this event has completed via `PJRT_Event_IsReady`.
   * @return `true` if ready, `false` if pending.
   */
  [[nodiscard]] bool is_ready() const noexcept;

  /**
   * @brief Resolves this event with `error_code` and `message` via
   * `PJRT_Event_Set`.
   * @param error_code Status code (`0` for OK).
   * @param message Optional error message string.
   * @return `Status` indicating success or failure.
   */
  [[nodiscard]] Status set(int32_t error_code = 0,
                           const char *message = nullptr) noexcept;

  /**
   * @brief Registers a readiness callback via `PJRT_Event_OnReady`.
   * @param callback C callback function pointer (`void (*)(PJRT_Error*,
   * void*)`).
   * @param user_arg Opaque user argument pointer passed to `callback`.
   * @return `Status` indicating success or failure.
   */
  [[nodiscard]] Status on_ready(PJRT_Event_OnReadyCallback callback,
                                void *user_arg) noexcept;

  /**
   * @brief Blocks until this event completes via `PJRT_Event_Await`.
   * @return `Status` indicating event completion status.
   */
  [[nodiscard]] Status await() const noexcept;

private:
  /** @brief Owned C event handle. */
  PJRT_Event *handle_;
};

/**
 * @brief Strongly-typed C++20 alias for the 64-byte
 * `LibTpuHostSimdCapabilities` host SIMD & emulated-TPU capability snapshot
 * (`HostSimdCapabilities`).
 */
using HostSimdCapabilities = LibTpuHostSimdCapabilities;

/**
 * @brief RAII wrapper over `PJRT_Client*`.
 */
class Client {
public:
  /**
   * @brief Constructs an empty `Client` or takes ownership of `handle`.
   * @param handle Raw `PJRT_Client*` pointer (defaults to `nullptr`).
   */
  explicit Client(PJRT_Client *handle = nullptr) noexcept;

  /**
   * @brief Destroys the `Client` and all owned device/memory handles.
   */
  ~Client() noexcept;

  /**
   * @brief Deleted copy constructor.
   * @param other Other client.
   */
  Client(const Client &other) = delete;

  /**
   * @brief Deleted copy assignment operator.
   * @param other Other client.
   * @return Reference to this client.
   */
  Client &operator=(const Client &other) = delete;

  /**
   * @brief Move constructor transferring ownership of `PJRT_Client*`.
   * @param other Rvalue client to move from.
   */
  Client(Client &&other) noexcept;

  /**
   * @brief Move assignment operator transferring ownership of `PJRT_Client*`.
   * @param other Rvalue client to move from.
   * @return Reference to this client.
   */
  Client &operator=(Client &&other) noexcept;

  /**
   * @brief Factory method creating and initializing a `Client`.
   * @param client_out Output `Client` receiving the initialized handle.
   * @return `Status` indicating success or failure.
   */
  [[nodiscard]] static Status create(Client *client_out) noexcept;

  /**
   * @brief Returns the number of addressable TPU devices managed by this
   * client.
   * @return Device count (`>= 0`), or `-1` if uninitialized.
   */
  [[nodiscard]] int32_t device_count() const noexcept;

  /**
   * @brief Returns the number of per-device `PJRT_NamedValue` attributes for
   * `device_id` via `PJRT_Device_GetAttributes`.
   * @param device_id Target logical TPU device ID.
   * @return Number of device attributes (`4` for valid devices, `0` on invalid
   * device).
   */
  [[nodiscard]] size_t
  device_attribute_count(uint32_t device_id) const noexcept;

  /**
   * @brief Allocates a device `Buffer` from host bytes.
   * @param device_id Target logical TPU device ID.
   * @param dtype Element data type.
   * @param dims Pointer to dimension extents array.
   * @param num_dims Number of dimensions.
   * @param host_data Source host byte pointer.
   * @param host_data_len Number of bytes in `host_data`.
   * @param buffer_out Output `Buffer` receiving the allocated tensor.
   * @return `Status` indicating success or failure.
   */
  [[nodiscard]] Status buffer_from_host(uint32_t device_id, DataType dtype,
                                        const int64_t *dims, size_t num_dims,
                                        const uint8_t *host_data,
                                        size_t host_data_len,
                                        Buffer *buffer_out) noexcept;

  /**
   * @brief Allocates a device `Buffer` from C++20 `std::span` dimension and
   * host byte views.
   * @param device_id Target logical TPU device ID.
   * @param dtype Element data type.
   * @param dims Span of dimension extents.
   * @param host_data Span of source host bytes.
   * @param buffer_out Output `Buffer` receiving the allocated tensor.
   * @return `Status` indicating success or failure.
   */
  [[nodiscard]] Status buffer_from_host(uint32_t device_id, DataType dtype,
                                        std::span<const int64_t> dims,
                                        std::span<const uint8_t> host_data,
                                        Buffer *buffer_out) noexcept;

  /**
   * @brief Streams a Safetensors / Orbax checkpoint file slice into a device
   * `Buffer` via zero-CPU-copy Linux `dma-buf` + `io_uring` `O_DIRECT` BAR2 P2P
   * (with transparent NUMA hugepage fallback when `strict_p2p == false`).
   * @param device_id Target logical TPU device ID.
   * @param dtype Element data type.
   * @param dims Span of dimension extents.
   * @param file_path Null-terminated UTF-8 path to the checkpoint file.
   * @param file_offset_bytes Byte offset inside `file_path`.
   * @param strict_p2p When `true`, returns an error if direct P2P is
   * unavailable.
   * @param buffer_out Output `Buffer` receiving the loaded tensor.
   * @return `Status` indicating P2P load success or failure.
   */
  [[nodiscard]] Status load_buffer_p2p(uint32_t device_id, DataType dtype,
                                       std::span<const int64_t> dims,
                                       const char *file_path,
                                       uint64_t file_offset_bytes,
                                       bool strict_p2p,
                                       Buffer *buffer_out) noexcept;

  /**
   * @brief Parses the 8-byte header of a `.safetensors` checkpoint shard and
   * streams `tensor_name` directly into single-device or sharded multi-chip
   * `Buffer` handles via BAR2 P2P (`libtpu_rs_load_safetensors_sharded_p2p`).
   * @param file_path Null-terminated UTF-8 filesystem path to `.safetensors`
   * file.
   * @param tensor_name Null-terminated UTF-8 tensor identifier inside the
   * header.
   * @param device_ids Ordered span of target logical TPU device IDs (`>= 1`).
   * @param placement Multi-chip shard placement policy (`ReplicatedAllChips`,
   * `RowShardedAxis0`, or `ColumnShardedAxis1`).
   * @param strict_p2p When `true`, rejects non-P2P topologies instead of NUMA
   * hugepage fallback.
   * @return `Result<std::vector<Buffer>>` containing one `Buffer` per target
   * device on success, or a non-OK `Status` on error.
   */
  [[nodiscard]] Result<std::vector<Buffer>>
  load_safetensors_p2p(const char *file_path, const char *tensor_name,
                       std::span<const uint32_t> device_ids,
                       CheckpointShardPlacement placement =
                           CheckpointShardPlacement::ReplicatedAllChips,
                       bool strict_p2p = false) noexcept;

  /**
   * @brief Parses an `Orbax` (`OCDBT` B-tree + Zarr v3) checkpoint shard and
   * streams `array_key` directly into single-device or sharded multi-chip
   * `Buffer` handles via BAR2 P2P (`libtpu_rs_load_orbax_ocdbt_sharded_p2p`).
   * @param manifest_path Null-terminated UTF-8 path to the `Orbax` OCDBT file.
   * @param array_key Null-terminated UTF-8 Zarr v3 array key inside the
   * manifest.
   * @param device_ids Ordered span of target logical TPU device IDs (`>= 1`).
   * @param placement Multi-chip shard placement policy (`ReplicatedAllChips`,
   * `RowShardedAxis0`, or `ColumnShardedAxis1`).
   * @param strict_p2p When `true`, rejects non-P2P topologies instead of NUMA
   * hugepage fallback.
   * @return `Result<std::vector<Buffer>>` containing one `Buffer` per target
   * device on success, or a non-OK `Status` on error.
   */
  [[nodiscard]] Result<std::vector<Buffer>>
  load_orbax_p2p(const char *manifest_path, const char *array_key,
                 std::span<const uint32_t> device_ids,
                 CheckpointShardPlacement placement =
                     CheckpointShardPlacement::ReplicatedAllChips,
                 bool strict_p2p = false) noexcept;

  /**
   * @brief Compiles and loads an HLO or `StableHLO` program.
   * @param format Null-terminated format string (`"mlir"` or `"hlo"`).
   * @param code Pointer to program source bytes.
   * @param code_len Length of `code` in bytes.
   * @param exec_out Output `LoadedExecutable` receiving the compiled program.
   * @return `Status` indicating compilation success or failure.
   */
  [[nodiscard]] Status compile(const char *format, const uint8_t *code,
                               size_t code_len,
                               LoadedExecutable *exec_out) noexcept;

  /**
   * @brief Compiles and loads an HLO or `StableHLO` program from
   * `std::string_view` views without manual pointer casts or byte lengths.
   * @param format Format string view (`"mlir"` or `"hlo"`).
   * @param code Program source or bytecode view.
   * @param exec_out Output `LoadedExecutable` receiving the compiled program.
   * @return `Status` indicating compilation success or failure.
   */
  [[nodiscard]] Status compile(std::string_view format, std::string_view code,
                               LoadedExecutable *exec_out) noexcept;

  /**
   * @brief Deserializes and loads a previously serialized executable.
   * @param bytes Pointer to serialized executable bytes.
   * @param bytes_len Length of `bytes` in bytes.
   * @param exec_out Output `LoadedExecutable` receiving the deserialized
   * program.
   * @return `Status` indicating deserialization success or failure.
   */
  [[nodiscard]] Status
  deserialize_executable(const uint8_t *bytes, size_t bytes_len,
                         LoadedExecutable *exec_out) noexcept;

  /**
   * @brief Compiles and executes an N-dimensional program over two typed host
   * buffers via `libtpu_rs_compile_and_execute_nd`.
   * @param device_id Target logical TPU device ID.
   * @param format Null-terminated format string (`"mlir"` or `"hlo"`).
   * @param code Pointer to program source or bytecode bytes.
   * @param code_len Byte length of `code`.
   * @param dtype Element data type.
   * @param dims Pointer to N-dimensional extent array.
   * @param num_dims Rank (`number of dimensions`).
   * @param in0_data First input host byte buffer.
   * @param in1_data Second input host byte buffer.
   * @param byte_len Byte length of `in0_data`, `in1_data`, and `out_data`.
   * @param out_data Destination host byte buffer of length `byte_len`.
   * @return `Status` indicating success or failure.
   */
  [[nodiscard]] Status
  compile_and_execute_nd(uint32_t device_id, const char *format,
                         const uint8_t *code, size_t code_len, DataType dtype,
                         const int64_t *dims, size_t num_dims,
                         const uint8_t *in0_data, const uint8_t *in1_data,
                         size_t byte_len, uint8_t *out_data) noexcept;

  /**
   * @brief Queries whether this client's devices are bound directly to physical
   * Cloud TPU silicon (`ExecutionBackend::PhysicalTpuSilicon`) or to the
   * offline software emulator (`ExecutionBackend::VirtualEmulator`).
   * @return Strongly-typed `ExecutionBackend` provenance (`Unknown` if null).
   */
  [[nodiscard]] ExecutionBackend execution_backend() const noexcept;

  /**
   * @brief Queries the physical Linux `PCIe` character-device attachment kind
   * of this client (`OfflineUnattached` when null or offline).
   * @return Strongly-typed `PciAttachment` discriminant.
   */
  [[nodiscard]] PciAttachment pci_attachment() const noexcept;

  /**
   * @brief Queries where tensor operations actually execute for `device_id` on
   * this client (`HostCpuSimdRuntime` when null or running on host CPU).
   * @param device_id Target logical TPU device ordinal (defaults to `0`).
   * @return Strongly-typed `ComputeProvenance` discriminant.
   */
  [[nodiscard]] ComputeProvenance
  compute_provenance(uint32_t device_id = 0U) const noexcept;

  /**
   * @brief Queries the 64-byte host SIMD & emulated-TPU capability snapshot
   * associated with this initialized `Client`.
   * @return `Result<HostSimdCapabilities>` on success, or
   * `ErrorCode::InvalidArgument` if this `Client` handle is null.
   */
  [[nodiscard]] Result<HostSimdCapabilities>
  host_simd_capabilities() const noexcept;

  /**
   * @brief Returns the underlying raw `PJRT_Client*` pointer.
   * @return Raw `PJRT_Client*` handle.
   */
  [[nodiscard]] PJRT_Client *raw() const noexcept;

private:
  /** @brief Owned C client handle. */
  PJRT_Client *handle_;
};

/**
 * @brief RAII wrapper over `TpuProfiler*`.
 */
class Profiler {
public:
  /**
   * @brief Creates and initializes a `Profiler` session.
   */
  Profiler() noexcept;

  /**
   * @brief Destroys the `Profiler` session.
   */
  ~Profiler() noexcept;

  /**
   * @brief Deleted copy constructor.
   * @param other Other profiler.
   */
  Profiler(const Profiler &other) = delete;

  /**
   * @brief Deleted copy assignment operator.
   * @param other Other profiler.
   * @return Reference to this profiler.
   */
  Profiler &operator=(const Profiler &other) = delete;

  /**
   * @brief Move constructor transferring ownership of `TpuProfiler*` and
   * `TpuStatus*`.
   * @param other Rvalue profiler to move from.
   */
  Profiler(Profiler &&other) noexcept;

  /**
   * @brief Move assignment operator transferring ownership of `TpuProfiler*`
   * and `TpuStatus*`.
   * @param other Rvalue profiler to move from.
   * @return Reference to this profiler.
   */
  Profiler &operator=(Profiler &&other) noexcept;

  /**
   * @brief Starts hardware and runtime trace collection.
   * @return `true` if started successfully, `false` otherwise.
   */
  [[nodiscard]] bool start() noexcept;

  /**
   * @brief Stops hardware and runtime trace collection.
   * @return `true` if stopped successfully, `false` otherwise.
   */
  [[nodiscard]] bool stop() noexcept;

  /**
   * @brief Returns the byte size of collected `XSpace` trace data.
   * @return Number of bytes available.
   */
  [[nodiscard]] size_t collect_size() noexcept;

  /**
   * @brief Merges per-host `tensorflow.profiler.XSpace` protobuf payloads
   * across `host_ids` onto a unified PTP/OCS-aligned pod timeline
   * (`libtpu_rs_merge_multihost_xspace_pb`).
   * @param pod_slice_id Multi-host pod slice ordinal.
   * @param skew_budget_ns Maximum tolerated inter-host clock skew in
   * nanoseconds.
   * @param host_ids Ordered span of participating host ordinals.
   * @param ptp_offsets_ns Span of signed IEEE-1588 PTP host offsets in
   * nanoseconds (same length as `host_ids`).
   * @param xspace_blobs Span of serialized per-host `XSpace` protobuf byte
   * views (same length as `host_ids`).
   * @return `Result<std::vector<std::byte>>` containing the merged pod `XSpace`
   * protobuf bytes on success, or a non-OK `Status` on skew/decode error.
   */
  [[nodiscard]] static Result<std::vector<std::byte>> merge_multihost_xspaces(
      uint32_t pod_slice_id, uint64_t skew_budget_ns,
      std::span<const uint32_t> host_ids,
      std::span<const int64_t> ptp_offsets_ns,
      std::span<const std::span<const std::byte>> xspace_blobs) noexcept;

  /**
   * @brief Merges multi-rack (`2`-`64+`-host) BAR0 `PMU` `XSpace` captures
   * correlated via `/dev/ptp*` PHC (`CLOCK_TAI`) and Optical OCS sync beacons
   * within `skew_budget_ns` (`libtpu_rs_merge_multihost_xspace`).
   * @param pod_slice_id Multi-rack pod slice ordinal.
   * @param skew_budget_ns Maximum tolerated inter-rack PTP clock skew in
   * nanoseconds (`<= 50 ns` default).
   * @param host_ids Ordered span of participating host ordinals.
   * @param ptp_offsets_ns Span of signed `/dev/ptp*` `CLOCK_TAI` offsets in
   * nanoseconds (same length as `host_ids`).
   * @param xspace_blobs Span of serialized per-host `XSpace` protobuf byte
   * views (same length as `host_ids`).
   * @return `Result<std::vector<std::byte>>` containing the merged multi-rack
   * `XSpace` protobuf bytes (including `/ocs:CircuitSwitch` planes), or a
   * non-OK `Status` on skew/decode error.
   */
  [[nodiscard]] static Result<std::vector<std::byte>> merge_multihost_xspace(
      uint32_t pod_slice_id, uint64_t skew_budget_ns,
      std::span<const uint32_t> host_ids,
      std::span<const int64_t> ptp_offsets_ns,
      std::span<const std::span<const std::byte>> xspace_blobs) noexcept;

private:
  /** @brief Owned C profiler handle. */
  TpuProfiler *handle_;
  /** @brief Owned C status handle used for profiler operations. */
  TpuStatus *status_;
};

/**
 * @brief Strongly-typed C++20 wrapper over the global `TpuTopology*` singleton.
 */
class Topology {
public:
  /**
   * @brief Constructs a `Topology` handle referencing the global TPU topology.
   */
  Topology() noexcept;

  /**
   * @brief Returns the number of logical devices per host.
   * @return Logical devices per host.
   */
  [[nodiscard]] int32_t logical_devices_per_host() const noexcept;

  /**
   * @brief Returns the X chip mesh bound.
   * @return X chip mesh bound.
   */
  [[nodiscard]] int32_t chip_bounds_x() const noexcept;

  /**
   * @brief Returns the Y chip mesh bound.
   * @return Y chip mesh bound.
   */
  [[nodiscard]] int32_t chip_bounds_y() const noexcept;

  /**
   * @brief Returns the Z chip mesh bound.
   * @return Z chip mesh bound.
   */
  [[nodiscard]] int32_t chip_bounds_z() const noexcept;

  /**
   * @brief Returns the TPU generation version integer (`TpuVersionEnum`).
   * @return TPU generation version (`5` for `v5e`).
   */
  [[nodiscard]] int32_t version() const noexcept;

  /**
   * @brief Queries the 3D process coordinates `(x, y, z)` for `process_id` via
   * `PJRT_TpuTopology_ProcessCoordFromId`.
   * @param process_id Target process ID.
   * @param coords_out Output 3-element `int32_t` array receiving `(x, y, z)`.
   * @return `Status` indicating success or failure.
   */
  [[nodiscard]] Status
  process_coord_from_id(size_t process_id,
                        int32_t coords_out[3]) const noexcept;

  /**
   * @brief Queries the global chip ID for 3D chip coordinates `(x, y, z)` via
   * `PJRT_TpuTopology_ChipIdFromCoord`.
   * @param x Chip X coordinate.
   * @param y Chip Y coordinate.
   * @param z Chip Z coordinate.
   * @return Global chip ID.
   */
  [[nodiscard]] size_t chip_id_from_coord(int32_t x, int32_t y,
                                          int32_t z) const noexcept;

  /**
   * @brief Computes the bounding subslice origin `(x, y, z)` for `device_ids`
   * via `PJRT_TpuTopology_ComputeSubsliceForDevices`.
   * @param device_ids Pointer to logical device IDs array.
   * @param num_devices Number of device IDs.
   * @param origin_out Output 3-element `int32_t` array receiving the origin.
   * @return `Status` indicating success or failure.
   */
  [[nodiscard]] Status
  compute_subslice_for_devices(const int32_t *device_ids, size_t num_devices,
                               int32_t origin_out[3]) const noexcept;

  /**
   * @brief Computes the bounding subslice origin `(x, y, z)` for `device_ids`
   * with explicit 3D `subslice_dims` via
   * `PJRT_TpuTopology_ComputeSubsliceForDevices`.
   * @param subslice_dims 3-element `(x, y, z)` subslice dimension bounds.
   * @param device_ids Pointer to logical device IDs array.
   * @param num_devices Number of device IDs.
   * @param origin_out Output 3-element `int32_t` array receiving the origin.
   * @return `Status` indicating success or failure.
   */
  [[nodiscard]] Status
  compute_subslice_for_devices(std::span<const int32_t, 3> subslice_dims,
                               const int32_t *device_ids, size_t num_devices,
                               int32_t origin_out[3]) const noexcept;

private:
  /** @brief Non-owning pointer to global `TpuTopology`. */
  const TpuTopology *handle_;
};

/**
 * @brief Strongly-typed C++20 RAII wrapper over `LibtpuSdk_Client*` driving
 * `GetLibtpuSdkApi()`.
 */
class SdkClient {
public:
  /**
   * @brief Constructs and initializes an `SdkClient` via
   * `GetLibtpuSdkApi()->client_create`.
   */
  SdkClient() noexcept;

  /**
   * @brief Destroys the `SdkClient` via `GetLibtpuSdkApi()->client_destroy`.
   */
  ~SdkClient() noexcept;

  /**
   * @brief Deleted copy constructor.
   * @param other Other SDK client.
   */
  SdkClient(const SdkClient &other) = delete;

  /**
   * @brief Deleted copy assignment operator.
   * @param other Other SDK client.
   * @return Reference to this SDK client.
   */
  SdkClient &operator=(const SdkClient &other) = delete;

  /**
   * @brief Move constructor transferring ownership of `LibtpuSdk_Client*`.
   * @param other Rvalue SDK client to move from.
   */
  SdkClient(SdkClient &&other) noexcept;

  /**
   * @brief Move assignment operator transferring ownership of
   * `LibtpuSdk_Client*`.
   * @param other Rvalue SDK client to move from.
   * @return Reference to this SDK client.
   */
  SdkClient &operator=(SdkClient &&other) noexcept;

  /**
   * @brief Queries the byte length of the runtime core state summary via
   * `GetLibtpuSdkApi()`.
   * @return Length of the core state summary string (`> 0`).
   */
  [[nodiscard]] size_t core_state_summary_size() const noexcept;

  /**
   * @brief Queries the number of per-device values for `metric_name` via
   * `GetLibtpuSdkApi()`.
   * @param metric_name Null-terminated metric identifier string.
   * @return Number of metric values across devices.
   */
  [[nodiscard]] size_t
  metric_value_count(const char *metric_name) const noexcept;

  /**
   * @brief Sums all per-device numeric values reported for `metric_name` via
   * `GetLibtpuSdkApi()`.
   * @param metric_name Null-terminated metric identifier string.
   * @return Sum of parsed `double` metric values across devices.
   */
  [[nodiscard]] double metric_sum(const char *metric_name) const noexcept;

  /**
   * @brief Queries the number of TPU chips discovered by
   * `GetLibtpuSdkApi()->get_chip_coordinates`.
   * @return Number of TPU chips on this host.
   */
  [[nodiscard]] size_t chip_count() const noexcept;

  /**
   * @brief Registers a debug callback via
   * `GetLibtpuSdkApi()->register_debug_callback`.
   * @param callback C callback function pointer (`void (*)(void*)`).
   * @param user_data Opaque user context pointer passed to `callback`.
   * @return Registered callback ID (`> 0`).
   */
  [[nodiscard]] int64_t register_debug_callback(const void *callback,
                                                void *user_data) noexcept;

  /**
   * @brief Unregisters a debug callback via
   * `GetLibtpuSdkApi()->unregister_debug_callback`.
   * @param callback_id Callback ID returned by `register_debug_callback`.
   * @return `true` if unregistered without error, `false` otherwise.
   */
  [[nodiscard]] bool unregister_debug_callback(int64_t callback_id) noexcept;

  /**
   * @brief Invokes all registered debug callbacks on this `SdkClient`.
   * @return Number of callbacks invoked.
   */
  [[nodiscard]] size_t trigger_debug_callbacks() const noexcept;

private:
  /** @brief Pointer to the static `LibtpuSdk_Api` vtable. */
  const LibtpuSdk_Api *api_;
  /** @brief Owned `LibtpuSdk_Client*` handle. */
  LibtpuSdk_Client *handle_;
};

/**
 * @brief Strongly-typed C++20 view over the static `PJRT_Api` (`1,144` bytes)
 * vtable and its 17-node `PJRT_Extension_Base` linked list.
 */
class PjrtApiView {
public:
  /**
   * @brief Constructs a `PjrtApiView` bound to `GetPjrtApi()`.
   */
  PjrtApiView() noexcept;

  /**
   * @brief Returns the `PJRT_Api` byte size (`1144`).
   * @return Byte size of `PJRT_Api`.
   */
  [[nodiscard]] size_t struct_size() const noexcept;

  /**
   * @brief Returns the `PJRT_Api_Version` minor version (`120`).
   * @return PJRT minor version number.
   */
  [[nodiscard]] int32_t minor_version() const noexcept;

  /**
   * @brief Counts the number of `PJRT_Extension_Base` nodes in the extension
   * chain (`18`).
   * @return Number of extensions linked from `extension_start`.
   */
  [[nodiscard]] size_t extension_count() const noexcept;

  /**
   * @brief Searches the `PJRT_Extension_Base` linked list for `ext_type`.
   * @param ext_type Numeric `PJRT_Extension_Type` discriminant.
   * @return Pointer to matching `PJRT_Extension_Base` or `nullptr` if not
   * found.
   */
  [[nodiscard]] const PJRT_Extension_Base *
  find_extension(int32_t ext_type) const noexcept;

  /**
   * @brief Queries the number of device memory descriptions (`4`: HBM, VMEM,
   * SMEM, pinned_host) via `PJRT_MemoryDescriptions_Extension`.
   * @return Number of device memory space descriptions (`4`).
   */
  [[nodiscard]] size_t memory_description_count() const noexcept;

  /**
   * @brief Queries and immediately destroys the default TPU memory layout via
   * `PJRT_Layouts_PJRT_Topology_GetDefaultLayout`.
   * @return `true` if a non-null `PJRT_Layouts_MemoryLayout*` was allocated.
   */
  [[nodiscard]] bool default_layout_allocated() const noexcept;

  /**
   * @brief Creates a `PJRT_RawBuffer` alias of `buf`, queries its device
   * pointer, and destroys the alias handle.
   * @param buf Source on-device `Buffer`.
   * @return Non-zero device pointer address.
   */
  [[nodiscard]] size_t create_raw_buffer_device_ptr(Buffer &buf) const noexcept;

  /**
   * @brief Initiates a simulated cross-host DCN transfer via
   * `PJRT_Transfers_CrossHostSend`.
   * @param transfer_tag Monotonic transfer tag.
   * @return Completed transfer status value (`>= 1`).
   */
  [[nodiscard]] size_t cross_host_send(size_t transfer_tag) const noexcept;

  /**
   * @brief Queries the serialized `PjRtRuntimeAbiVersionProto` byte length via
   * `PJRT_AbiVersion_RuntimeToProto`.
   * @return Serialized runtime ABI version byte length (`> 0`).
   */
  [[nodiscard]] size_t runtime_abi_version_proto_size() const noexcept;

  /**
   * @brief Queries the serialized `PjRtExecutableAbiVersionProto` byte length
   * via `PJRT_AbiVersion_ExecutableToProto`.
   * @return Serialized executable ABI version byte length (`> 0`).
   */
  [[nodiscard]] size_t executable_abi_version_proto_size() const noexcept;

  /**
   * @brief Queries the 64-bit platform ID via
   * `PJRT_AbiVersion_RuntimePlatformId`.
   * @return Non-zero TPU platform ID (`0x54505500`).
   */
  [[nodiscard]] size_t abi_platform_id() const noexcept;

  /**
   * @brief Allocates and immediately destroys a `PJRT_ExecutableMetadata`
   * holder via `PJRT_ExecutableMetadata_Get` and
   * `PJRT_ExecutableMetadata_Destroy`.
   * @return `true` if a non-null metadata holder was allocated.
   */
  [[nodiscard]] bool executable_metadata_allocated() const noexcept;

  /**
   * @brief Allocates and immediately frees `size` bytes of pinned host memory
   * via `PJRT_HostMemoryAllocator_Allocate`.
   * @param size Requested byte size (`>= 1`).
   * @return `true` if a non-null host buffer was allocated and freed.
   */
  [[nodiscard]] bool allocate_host_memory(size_t size) const noexcept;

private:
  /** @brief Non-owning pointer to static `PJRT_Api` vtable. */
  const PJRT_Api *api_;
};

/**
 * @brief Non-owning strongly-typed C++20 view over a `PJRT_Device*`.
 */
class Device {
public:
  /**
   * @brief Constructs a `Device` view over `handle`.
   * @param handle Raw `PJRT_Device*` pointer (defaults to `nullptr`).
   */
  explicit Device(PJRT_Device *handle = nullptr) noexcept;

  /**
   * @brief Returns the underlying raw `PJRT_Device*` pointer.
   * @return Raw `PJRT_Device*` handle.
   */
  [[nodiscard]] PJRT_Device *raw() const noexcept;

private:
  /** @brief Non-owning C device handle. */
  PJRT_Device *handle_;
};

/**
 * @brief Non-owning strongly-typed C++20 view over a `PJRT_Memory*`.
 */
class Memory {
public:
  /**
   * @brief Constructs a `Memory` view over `handle`.
   * @param handle Raw `PJRT_Memory*` pointer (defaults to `nullptr`).
   */
  explicit Memory(PJRT_Memory *handle = nullptr) noexcept;

  /**
   * @brief Returns the underlying raw `PJRT_Memory*` pointer.
   * @return Raw `PJRT_Memory*` handle.
   */
  [[nodiscard]] PJRT_Memory *raw() const noexcept;

private:
  /** @brief Non-owning C memory handle. */
  PJRT_Memory *handle_;
};

/**
 * @brief Strongly-typed C++20 move-only RAII owner over a `PJRT_Executable*`.
 */
class Executable {
public:
  /**
   * @brief Constructs an `Executable` taking ownership of `handle`.
   * @param handle Raw `PJRT_Executable*` pointer (defaults to `nullptr`).
   */
  explicit Executable(PJRT_Executable *handle = nullptr) noexcept;

  /**
   * @brief Destroys the underlying `PJRT_Executable*` via
   * `GetPjrtApi()->pjrt_executable_destroy`.
   */
  ~Executable() noexcept;

  /**
   * @brief Deleted copy constructor.
   * @param other Other executable.
   */
  Executable(const Executable &other) = delete;

  /**
   * @brief Deleted copy assignment operator.
   * @param other Other executable.
   * @return Reference to this executable.
   */
  Executable &operator=(const Executable &other) = delete;

  /**
   * @brief Move constructor transferring ownership of `PJRT_Executable*`.
   * @param other Rvalue executable to move from.
   */
  Executable(Executable &&other) noexcept;

  /**
   * @brief Move assignment operator transferring ownership of
   * `PJRT_Executable*`.
   * @param other Rvalue executable to move from.
   * @return Reference to this executable.
   */
  Executable &operator=(Executable &&other) noexcept;

  /**
   * @brief Returns the underlying raw `PJRT_Executable*` pointer.
   * @return Raw `PJRT_Executable*` handle.
   */
  [[nodiscard]] PJRT_Executable *raw() const noexcept;

private:
  /** @brief Owned C executable handle. */
  PJRT_Executable *handle_;
};

/** @brief Type alias for `SdkClient` (`SdkMonitor`). */
using SdkMonitor = SdkClient;

/**
 * @brief Strongly-typed C++20 RAII wrapper over `PJRT_PhaseCompile_Extension`.
 */
class PhaseCompiler {
public:
  /**
   * @brief Acquires a `PhaseCompiler` handle via
   * `PJRT_PhaseCompile_GetCompiler`.
   */
  PhaseCompiler() noexcept;

  /**
   * @brief Releases the `PhaseCompiler` handle via
   * `PJRT_PhaseCompile_DestroyCompiler`.
   */
  ~PhaseCompiler() noexcept;

  /**
   * @brief Deleted copy constructor.
   * @param other Other phase compiler.
   */
  PhaseCompiler(const PhaseCompiler &other) = delete;

  /**
   * @brief Deleted copy assignment operator.
   * @param other Other phase compiler.
   * @return Reference to this phase compiler.
   */
  PhaseCompiler &operator=(const PhaseCompiler &other) = delete;

  /**
   * @brief Move constructor transferring ownership of the phase compiler
   * handle.
   * @param other Rvalue phase compiler to move from.
   */
  PhaseCompiler(PhaseCompiler &&other) noexcept;

  /**
   * @brief Move assignment operator transferring ownership of the phase
   * compiler handle.
   * @param other Rvalue phase compiler to move from.
   * @return Reference to this phase compiler.
   */
  PhaseCompiler &operator=(PhaseCompiler &&other) noexcept;

  /**
   * @brief Queries the number of supported compilation phases (`5`).
   * @return Number of canonical compilation phases.
   */
  [[nodiscard]] size_t phase_count() const noexcept;

  /**
   * @brief Runs a named compilation phase on `input_bytes`.
   * @param phase_name Null-terminated compilation phase name.
   * @param input_bytes Pointer to MLIR or HLO program bytes.
   * @param input_size Byte length of `input_bytes`.
   * @return Output serialized partial program byte size (`> 0`).
   */
  [[nodiscard]] size_t run_phase(const char *phase_name,
                                 const char *input_bytes,
                                 size_t input_size) noexcept;

private:
  /** @brief Opaque phase compiler handle ID. */
  size_t handle_;
};

/**
 * @brief Strongly-typed C++20 RAII wrapper over `PJRT_Megascale_Extension`.
 */
class MegascaleContext {
public:
  /**
   * @brief Creates a `MegascaleContext` via
   * `PJRT_Megascale_CreateClientContext`.
   */
  MegascaleContext() noexcept;

  /**
   * @brief Deletes the `MegascaleContext` via
   * `PJRT_Megascale_DeleteClientContext`.
   */
  ~MegascaleContext() noexcept;

  /**
   * @brief Deleted copy constructor.
   * @param other Other Megascale context.
   */
  MegascaleContext(const MegascaleContext &other) = delete;

  /**
   * @brief Deleted copy assignment operator.
   * @param other Other Megascale context.
   * @return Reference to this Megascale context.
   */
  MegascaleContext &operator=(const MegascaleContext &other) = delete;

  /**
   * @brief Move constructor transferring ownership of the Megascale context.
   * @param other Rvalue Megascale context to move from.
   */
  MegascaleContext(MegascaleContext &&other) noexcept;

  /**
   * @brief Move assignment operator transferring ownership of the Megascale
   * context.
   * @param other Rvalue Megascale context to move from.
   * @return Reference to this Megascale context.
   */
  MegascaleContext &operator=(MegascaleContext &&other) noexcept;

  /**
   * @brief Executes a multi-slice Megascale barrier and returns the barrier
   * count.
   * @return Completed barrier count (`>= 1`).
   */
  [[nodiscard]] size_t barrier() noexcept;

  /**
   * @brief Queries the number of slices in the Megascale topology.
   * @return Number of slices (`>= 1`).
   */
  [[nodiscard]] size_t num_slices() const noexcept;

private:
  /** @brief Opaque Megascale context handle ID. */
  size_t handle_;
};

/**
 * @brief Strongly-typed C++20 RAII wrapper over `TpuEmbeddingEngineState*`.
 */
class EmbeddingEngine {
public:
  /**
   * @brief Allocates a `TpuEmbeddingEngineState` via
   * `TpuEmbeddingEngineState_Create`.
   */
  EmbeddingEngine() noexcept;

  /**
   * @brief Frees the `TpuEmbeddingEngineState` via
   * `TpuEmbeddingEngineState_Free`.
   */
  ~EmbeddingEngine() noexcept;

  /**
   * @brief Deleted copy constructor.
   * @param other Other embedding engine.
   */
  EmbeddingEngine(const EmbeddingEngine &other) = delete;

  /**
   * @brief Deleted copy assignment operator.
   * @param other Other embedding engine.
   * @return Reference to this embedding engine.
   */
  EmbeddingEngine &operator=(const EmbeddingEngine &other) = delete;

  /**
   * @brief Returns the internal `TpuEmbeddingEngineState` state pointer.
   * @return Non-null internal state pointer.
   */
  [[nodiscard]] const void *raw_state() const noexcept;

  /**
   * @brief Returns the strongly-typed `TpuEmbeddingEngineState*` handle.
   * @return Non-null `TpuEmbeddingEngineState*` handle.
   */
  [[nodiscard]] const TpuEmbeddingEngineState *state_handle() const noexcept;

  /**
   * @brief Runs `TpuEmbeddingEngine_ExecutePartitioner` on `config_bytes`.
   * @param config_bytes Pointer to serialized `TpuEmbeddingConfigurationProto`
   * bytes.
   * @param config_size Byte length of `config_bytes`.
   * @return Partitioned common configuration string.
   */
  [[nodiscard]] std::string partition_parameters(const char *config_bytes,
                                                 size_t config_size) noexcept;

  /**
   * @brief Writes float parameters into `table_name` via
   * `TpuEmbeddingEngine_WriteParameters`.
   * @param table_name Null-terminated embedding table name.
   * @param table_name_len Byte length of `table_name`.
   * @param values Source `float` parameter array.
   * @param count Number of `float` elements in `values`.
   * @return Number of `float` parameters written.
   */
  [[nodiscard]] size_t write_parameters(const char *table_name,
                                        size_t table_name_len,
                                        const float *values,
                                        size_t count) noexcept;

  /**
   * @brief Reads `count` float parameters from `table_name` into `out_values`
   * via `TpuEmbeddingEngine_ReadParameters`.
   * @param table_name Null-terminated embedding table name.
   * @param table_name_len Byte length of `table_name`.
   * @param out_values Destination `float` parameter array.
   * @param count Number of `float` elements to read.
   * @return Number of `float` parameters read from `table_name`.
   */
  [[nodiscard]] size_t read_parameters(const char *table_name,
                                       size_t table_name_len, float *out_values,
                                       size_t count) noexcept;

  /**
   * @brief Builds the XLA computation for receiving SparseCore embedding
   * activations via `TpuEmbeddingEngine_RecvActivationsComputation`.
   * @return Serialized XLA HLO computation byte size (`> 0`).
   */
  [[nodiscard]] size_t build_load_optimizer_hlo() noexcept;

private:
  /** @brief Owned `TpuEmbeddingEngineState*` handle. */
  TpuEmbeddingEngineState *state_;
};

/**
 * @brief Strongly-typed C++20 RAII wrapper over `PJRT_Collectives_Extension`
 * communicator handles.
 */
class Communicator {
public:
  /**
   * @brief Creates a single-rank ICI/DCN `Communicator` via
   * `PJRT_Collectives_CreateCommunicator`.
   */
  Communicator() noexcept;

  /**
   * @brief Creates a multi-rank `Communicator` participant for `device_ids` via
   * `PJRT_Collectives_CreateCommunicator`.
   * @param device_ids Ordered participating logical device IDs.
   */
  explicit Communicator(std::span<const int32_t> device_ids) noexcept;

  /**
   * @brief Destroys the `Communicator` via `PJRT_Communicator_Destroy`.
   */
  ~Communicator() noexcept;

  /**
   * @brief Deleted copy constructor.
   * @param other Other communicator.
   */
  Communicator(const Communicator &other) = delete;

  /**
   * @brief Deleted copy assignment operator.
   * @param other Other communicator.
   * @return Reference to this communicator.
   */
  Communicator &operator=(const Communicator &other) = delete;

  /**
   * @brief Move constructor transferring ownership of the communicator handle.
   * @param other Rvalue communicator to move from.
   */
  Communicator(Communicator &&other) noexcept;

  /**
   * @brief Move assignment operator transferring ownership of the communicator
   * handle.
   * @param other Rvalue communicator to move from.
   * @return Reference to this communicator.
   */
  Communicator &operator=(Communicator &&other) noexcept;

  /**
   * @brief Executes an `AllReduce` operation copying/reducing from `send_buf`
   * into `recv_buf`.
   * @param send_buf Source on-device `Buffer`.
   * @param recv_buf Destination on-device `Buffer`.
   * @param count Number of elements to reduce.
   * @return `Status` indicating completion status.
   */
  [[nodiscard]] Status all_reduce(Buffer &send_buf, Buffer *recv_buf,
                                  size_t count) noexcept;

  /**
   * @brief Executes a `ReduceScatter` operation from `send_buf` into
   * `recv_buf`.
   * @param send_buf Source on-device `Buffer`.
   * @param recv_buf Destination on-device `Buffer`.
   * @param count Number of elements to reduce-scatter.
   * @return `Status` indicating completion status.
   */
  [[nodiscard]] Status reduce_scatter(Buffer &send_buf, Buffer *recv_buf,
                                      size_t count) noexcept;

  /**
   * @brief Executes an `AllGather` operation from `send_buf` into `recv_buf`.
   * @param send_buf Source on-device `Buffer`.
   * @param recv_buf Destination on-device `Buffer`.
   * @param count Number of elements to gather.
   * @return `Status` indicating completion status.
   */
  [[nodiscard]] Status all_gather(Buffer &send_buf, Buffer *recv_buf,
                                  size_t count) noexcept;

  /**
   * @brief Executes an `AllToAll` operation from `send_buf` into `recv_buf`.
   * @param send_buf Source on-device `Buffer`.
   * @param recv_buf Destination on-device `Buffer`.
   * @param count Number of elements to exchange.
   * @return `Status` indicating completion status.
   */
  [[nodiscard]] Status all_to_all(Buffer &send_buf, Buffer *recv_buf,
                                  size_t count) noexcept;

  /**
   * @brief Executes a `CollectivePermute` operation from `send_buf` into
   * `recv_buf`.
   * @param send_buf Source on-device `Buffer`.
   * @param recv_buf Destination on-device `Buffer`.
   * @param count Number of elements to permute.
   * @return `Status` indicating completion status.
   */
  [[nodiscard]] Status collective_permute(Buffer &send_buf, Buffer *recv_buf,
                                          size_t count) noexcept;

  /**
   * @brief Executes a `CollectivePermute` operation with explicit `(src, dst)`
   * rank pairs flattened in `source_target_pairs`.
   * @param send_buf Source on-device `Buffer`.
   * @param recv_buf Destination on-device `Buffer`.
   * @param count Number of elements to permute.
   * @param source_target_pairs Interleaved `[src0, dst0, src1, dst1, ...]` rank
   * pairs.
   * @return `Status` indicating completion status.
   */
  [[nodiscard]] Status
  collective_permute(Buffer &send_buf, Buffer *recv_buf, size_t count,
                     std::span<const int32_t> source_target_pairs) noexcept;

  /**
   * @brief Queries the communicator description string via
   * `PJRT_Communicator_ToString`.
   * @return Communicator description `std::string`.
   */
  [[nodiscard]] std::string to_string() const noexcept;

private:
  /** @brief Owned strongly-typed `PJRT_Collectives_Communicator*` handle. */
  PJRT_Collectives_Communicator *handle_;
};

/**
 * @brief Strongly-typed C++20 move-only RAII wrapper over
 * `PJRT_AsyncHostToDeviceTransferManager*`.
 */
class AsyncTransferManager {
public:
  /**
   * @brief Creates an `AsyncTransferManager` for `client` via
   * `PJRT_Client_CreateBuffersForAsyncHostToDevice`.
   * @param client Owning `Client` reference.
   */
  explicit AsyncTransferManager(const Client &client) noexcept;

  /**
   * @brief Destroys the underlying `PJRT_AsyncHostToDeviceTransferManager*`
   * handle.
   */
  ~AsyncTransferManager() noexcept;

  /**
   * @brief Deleted copy constructor.
   * @param other Other transfer manager.
   */
  AsyncTransferManager(const AsyncTransferManager &other) = delete;

  /**
   * @brief Deleted copy assignment operator.
   * @param other Other transfer manager.
   * @return Reference to this transfer manager.
   */
  AsyncTransferManager &operator=(const AsyncTransferManager &other) = delete;

  /**
   * @brief Move constructor transferring ownership of the transfer manager
   * handle.
   * @param other Rvalue transfer manager to move from.
   */
  AsyncTransferManager(AsyncTransferManager &&other) noexcept;

  /**
   * @brief Move assignment operator transferring ownership of the transfer
   * manager handle.
   * @param other Rvalue transfer manager to move from.
   * @return Reference to this transfer manager.
   */
  AsyncTransferManager &operator=(AsyncTransferManager &&other) noexcept;

  /**
   * @brief Transfers `transfer_size` bytes from `data` into buffer
   * `buffer_index`.
   * @param buffer_index Target buffer index (`>= 0`).
   * @param data Host byte buffer pointer.
   * @param offset Byte offset into target buffer.
   * @param transfer_size Number of bytes to transfer.
   * @param is_last_transfer `true` if this chunk completes the buffer transfer.
   * @return `Status` indicating completion status.
   */
  [[nodiscard]] Status transfer_data(int32_t buffer_index, const void *data,
                                     int64_t offset, int64_t transfer_size,
                                     bool is_last_transfer) noexcept;

  /**
   * @brief Retrieves the completed `Buffer` at `buffer_index`.
   * @param buffer_index Target buffer index (`>= 0`).
   * @param out_buffer Output `Buffer` receiving ownership of the device buffer.
   * @return `Status` indicating completion status.
   */
  [[nodiscard]] Status retrieve_buffer(int32_t buffer_index,
                                       Buffer *out_buffer) noexcept;

  /**
   * @brief Queries the byte size of buffer `buffer_index`.
   * @param buffer_index Target buffer index (`>= 0`).
   * @return Byte size of buffer `buffer_index`.
   */
  [[nodiscard]] size_t buffer_size(int32_t buffer_index) const noexcept;

  /**
   * @brief Queries the target `PJRT_Device*` associated with this transfer
   * manager.
   * @return Raw `PJRT_Device*` pointer (or `nullptr`).
   */
  [[nodiscard]] PJRT_Device *device() const noexcept;

private:
  /** @brief Owned `PJRT_AsyncHostToDeviceTransferManager*` handle. */
  PJRT_AsyncHostToDeviceTransferManager *handle_;
};

/**
 * @brief Strongly-typed C++20 inspector over `PJRT_TpuExecutable_Extension`
 * (`ext_type = 17`).
 */
class TpuExecutableInspector {
public:
  /**
   * @brief Constructs a `TpuExecutableInspector` over an optional
   * `PJRT_Executable*`.
   * @param executable Raw `PJRT_Executable*` handle (defaults to `nullptr`).
   */
  explicit TpuExecutableInspector(
      PJRT_Executable *executable = nullptr) noexcept;

  /**
   * @brief Queries the serialized `TargetArgumentsProto` byte length via
   * `PJRT_TpuExecutable_GetTargetArguments`.
   * @return Serialized `TargetArgumentsProto` size in bytes (`> 0`).
   */
  [[nodiscard]] size_t target_arguments_size() const noexcept;

  /**
   * @brief Queries the serialized `HloModuleProtoWithConfig` byte length via
   * `PJRT_TpuExecutable_GetHloModuleWithConfig`.
   * @return Serialized `HloModuleProtoWithConfig` size in bytes (`> 0`).
   */
  [[nodiscard]] size_t hlo_module_with_config_size() const noexcept;

  /**
   * @brief Queries the generated code size in bytes via
   * `PJRT_TpuExecutable_GetCompiledMemoryStats`.
   * @return Generated VLIW code size in bytes (`> 0`).
   */
  [[nodiscard]] int64_t generated_code_size_bytes() const noexcept;

  /**
   * @brief Sets and reads back a `TpuCompilationEnvironmentProto` flag via
   * `PJRT_TpuExecutable_SetTpuCompilationEnv` and
   * `PJRT_TpuExecutable_GetTpuCompilationEnvFieldAsString`.
   * @param field_tag Protobuf field number (`>= 1`).
   * @return Current number of compilation environment overrides (`>= 1`).
   */
  [[nodiscard]] size_t
  set_and_query_compilation_env(size_t field_tag) const noexcept;

  /**
   * @brief Queries the serialized `xla.BufferAssignmentProto` byte length for
   * `loaded` via `libtpu_rs_executable_buffer_assignment_proto`.
   * @param loaded Reference to a `LoadedExecutable`.
   * @return Serialized `BufferAssignmentProto` size in bytes (`0` if null).
   */
  [[nodiscard]] size_t
  buffer_assignment_size(const LoadedExecutable &loaded) const noexcept;

private:
  /** @brief Non-owning `PJRT_Executable*` handle. */
  PJRT_Executable *executable_;
};

/**
 * @brief Strongly-typed C++20 inspector over `PJRT_Shardings_Extension`
 * (`ext_type = 19`).
 */
class ShardingsInspector {
public:
  /**
   * @brief Constructs a `ShardingsInspector` over an optional
   * `PJRT_Executable*`.
   * @param executable Raw `PJRT_Executable*` handle (defaults to `nullptr`).
   */
  explicit ShardingsInspector(PJRT_Executable *executable = nullptr) noexcept;

  /**
   * @brief Queries the number of parameter `xla.OpSharding` entries via
   * `PJRT_Shardings_ParameterShardings`.
   * @return Number of parameter shardings (`>= 1`).
   */
  [[nodiscard]] size_t parameter_sharding_count() const noexcept;

  /**
   * @brief Queries the number of output `xla.OpSharding` entries via
   * `PJRT_Shardings_OutputShardings`.
   * @return Number of output shardings (`>= 1`).
   */
  [[nodiscard]] size_t output_sharding_count() const noexcept;

  /**
   * @brief Queries the serialized `xla.OpSharding` protobuf bytes for parameter
   * `index` via `PJRT_Shardings_ParameterShardings`.
   * @param index Zero-based parameter index.
   * @return Serialized `xla.OpSharding` wire bytes (or `""` if `index` is out
   * of range).
   */
  [[nodiscard]] std::string
  parameter_sharding_bytes(size_t index) const noexcept;

  /**
   * @brief Queries the serialized `xla.OpSharding` protobuf bytes for output
   * `index` via `PJRT_Shardings_OutputShardings`.
   * @param index Zero-based output index.
   * @return Serialized `xla.OpSharding` wire bytes (or `""` if `index` is out
   * of range).
   */
  [[nodiscard]] std::string output_sharding_bytes(size_t index) const noexcept;

private:
  /** @brief Non-owning `PJRT_Executable*` handle. */
  PJRT_Executable *executable_;
};

/** @brief Type alias for `Communicator` (`CollectiveCommunicator`). */
using CollectiveCommunicator = Communicator;

/** @brief Type alias for `Communicator` (`CollectivesCommunicator`). */
using CollectivesCommunicator = Communicator;

/** @brief Type alias for `MegascaleContext` (`MegaScaleContext`). */
using MegaScaleContext = MegascaleContext;

/** @brief Type alias for `MegascaleContext` (`MultiSliceCoordinator`). */
using MultiSliceCoordinator = MegascaleContext;

/**
 * @brief Looks up a float property named `target_name` inside a
 * `PJRT_NamedValue` array.
 * @param properties Pointer to `PJRT_NamedValue` array (or `nullptr`).
 * @param num_properties Number of elements in `properties`.
 * @param target_name Exact UTF-8 property name to match (e.g., `"flops"`).
 * @return Decoded `float` property value, or `0.0F` if null or absent.
 */
[[nodiscard]] float
find_named_float_property(const PJRT_NamedValue *properties,
                          size_t num_properties,
                          std::string_view target_name) noexcept;

/**
 * @brief Strongly-typed C++20 move-only RAII wrapper over `PJRT_RawBuffer*`
 * (`PJRT_RawBuffer_Extension`).
 */
class RawBuffer {
public:
  /**
   * @brief Constructs an empty `RawBuffer` or takes ownership of `handle`.
   * @param handle Raw `PJRT_RawBuffer*` pointer (defaults to `nullptr`).
   */
  explicit RawBuffer(PJRT_RawBuffer *handle = nullptr) noexcept;

  /**
   * @brief Destroys the owned `PJRT_RawBuffer*` via `PJRT_RawBuffer_Destroy`.
   */
  ~RawBuffer() noexcept;

  /**
   * @brief Deleted copy constructor.
   * @param other Other raw buffer.
   */
  RawBuffer(const RawBuffer &other) = delete;

  /**
   * @brief Deleted copy assignment operator.
   * @param other Other raw buffer.
   * @return Reference to this raw buffer.
   */
  RawBuffer &operator=(const RawBuffer &other) = delete;

  /**
   * @brief Move constructor transferring ownership of `PJRT_RawBuffer*`.
   * @param other Rvalue raw buffer to move from.
   */
  RawBuffer(RawBuffer &&other) noexcept;

  /**
   * @brief Move assignment operator transferring ownership of
   * `PJRT_RawBuffer*`.
   * @param other Rvalue raw buffer to move from.
   * @return Reference to this raw buffer.
   */
  RawBuffer &operator=(RawBuffer &&other) noexcept;

  /**
   * @brief Creates a `RawBuffer` alias over `buffer` via
   * `PJRT_RawBuffer_CreateRawAliasOfBuffer`.
   * @param buffer Source on-device `Buffer`.
   * @param out Output `RawBuffer` receiving ownership of the created alias.
   * @return `Status` indicating creation success or failure.
   */
  [[nodiscard]] static Status create_from_buffer(const Buffer &buffer,
                                                 RawBuffer *out) noexcept;

  /**
   * @brief Queries the device/host pointer via `PJRT_RawBuffer_GetHostPointer`.
   * @return Device/host pointer (or `nullptr` if uninitialized).
   */
  [[nodiscard]] void *host_pointer() const noexcept;

  /**
   * @brief Queries the on-device byte size via
   * `PJRT_RawBuffer_GetOnDeviceSizeInBytes`.
   * @return On-device byte size (`0` if uninitialized).
   */
  [[nodiscard]] size_t on_device_size_bytes() const noexcept;

  /**
   * @brief Queries the `PJRT_Memory*` space via
   * `PJRT_RawBuffer_GetMemorySpace`.
   * @return `PJRT_Memory*` handle (or `nullptr`).
   */
  [[nodiscard]] PJRT_Memory *memory_space() const noexcept;

  /**
   * @brief Copies `transfer_size` bytes from `src` into device HBM at `offset`
   * via `PJRT_RawBuffer_CopyRawHostToDevice`.
   * @param src Source host buffer pointer.
   * @param offset Byte offset within the raw buffer (`>= 0`).
   * @param transfer_size Number of bytes to write (`>= 0`).
   * @return `Status` indicating completion or bounds/null error.
   */
  [[nodiscard]] Status copy_raw_host_to_device(const void *src, int64_t offset,
                                               int64_t transfer_size) noexcept;

  /**
   * @brief Copies `transfer_size` bytes from device HBM at `offset` into `dst`
   * via `PJRT_RawBuffer_CopyRawDeviceToHost`.
   * @param dst Destination host buffer pointer.
   * @param offset Byte offset within the raw buffer (`>= 0`).
   * @param transfer_size Number of bytes to read (`>= 0`).
   * @return `Status` indicating completion or bounds/null error.
   */
  [[nodiscard]] Status
  copy_raw_device_to_host(void *dst, int64_t offset,
                          int64_t transfer_size) const noexcept;

  /**
   * @brief Returns the underlying raw `PJRT_RawBuffer*` handle.
   * @return Raw `PJRT_RawBuffer*` pointer.
   */
  [[nodiscard]] PJRT_RawBuffer *raw() const noexcept;

private:
  /** @brief Owned `PJRT_RawBuffer*` handle. */
  PJRT_RawBuffer *handle_;
};

/**
 * @brief Strongly-typed C++20 move-only RAII wrapper over
 * `PJRT_MultiSlice_Config*` (`PJRT_MultiSlice_Extension`).
 */
class MultiSliceConfig {
public:
  /**
   * @brief Creates a default `MultiSliceConfig` via
   * `PJRT_Megascale_CreateDefaultConfig`.
   * @param topology Optional `const PJRT_TopologyDescription*` (defaults to
   * `nullptr`).
   */
  explicit MultiSliceConfig(
      const PJRT_TopologyDescription *topology = nullptr) noexcept;

  /**
   * @brief Destroys the owned `PJRT_MultiSlice_Config*` via
   * `PJRT_MultiSlice_Config_Destroy`.
   */
  ~MultiSliceConfig() noexcept;

  /**
   * @brief Deleted copy constructor.
   * @param other Other multi-slice config.
   */
  MultiSliceConfig(const MultiSliceConfig &other) = delete;

  /**
   * @brief Deleted copy assignment operator.
   * @param other Other multi-slice config.
   * @return Reference to this multi-slice config.
   */
  MultiSliceConfig &operator=(const MultiSliceConfig &other) = delete;

  /**
   * @brief Move constructor transferring ownership of
   * `PJRT_MultiSlice_Config*`.
   * @param other Rvalue multi-slice config to move from.
   */
  MultiSliceConfig(MultiSliceConfig &&other) noexcept;

  /**
   * @brief Move assignment operator transferring ownership of
   * `PJRT_MultiSlice_Config*`.
   * @param other Rvalue multi-slice config to move from.
   * @return Reference to this multi-slice config.
   */
  MultiSliceConfig &operator=(MultiSliceConfig &&other) noexcept;

  /**
   * @brief Queries total slice count via `PJRT_MultiSlice_Config_NumSlices`.
   * @return Number of slices (`>= 1`, or `0` if moved-from).
   */
  [[nodiscard]] size_t num_slices() const noexcept;

  /**
   * @brief Queries devices-per-slice count via
   * `PJRT_MultiSlice_Config_NumDevicesPerSlice`.
   * @return Number of devices per slice (`>= 1`, or `0` if moved-from).
   */
  [[nodiscard]] size_t num_devices_per_slice() const noexcept;

  /**
   * @brief Queries local slice ID via `PJRT_MultiSlice_Config_SliceId`.
   * @return Local slice ID.
   */
  [[nodiscard]] size_t slice_id() const noexcept;

  /**
   * @brief Serializes this `MultiSliceConfig` via
   * `PJRT_MultiSlice_Config_Serialize`.
   * @return Serialized protobuf wire bytes (`""` if moved-from).
   */
  [[nodiscard]] std::string serialize() const noexcept;

  /**
   * @brief Returns the underlying raw `PJRT_MultiSlice_Config*` handle.
   * @return Raw `PJRT_MultiSlice_Config*` pointer.
   */
  [[nodiscard]] PJRT_MultiSlice_Config *raw() const noexcept;

private:
  /** @brief Owned `PJRT_MultiSlice_Config*` handle. */
  PJRT_MultiSlice_Config *handle_;
};

/**
 * @brief Strongly-typed C++20 move-only RAII registration guard over
 * `PJRT_XlaTransform_Extension` (`PJRT_XlaTransform_Register` / `Unregister` /
 * `List`).
 */
class XlaTransform {
public:
  /**
   * @brief Constructs an empty unregistered `XlaTransform`.
   */
  XlaTransform() noexcept;

  /**
   * @brief Unregisters the owned XLA transform pass if active.
   */
  ~XlaTransform() noexcept;

  /**
   * @brief Deleted copy constructor.
   * @param other Other XLA transform guard.
   */
  XlaTransform(const XlaTransform &other) = delete;

  /**
   * @brief Deleted copy assignment operator.
   * @param other Other XLA transform guard.
   * @return Reference to this XLA transform guard.
   */
  XlaTransform &operator=(const XlaTransform &other) = delete;

  /**
   * @brief Move constructor transferring registration ownership.
   * @param other Rvalue XLA transform guard to move from.
   */
  XlaTransform(XlaTransform &&other) noexcept;

  /**
   * @brief Move assignment operator transferring registration ownership.
   * @param other Rvalue XLA transform guard to move from.
   * @return Reference to this XLA transform guard.
   */
  XlaTransform &operator=(XlaTransform &&other) noexcept;

  /**
   * @brief Registers a custom XLA transform pass named `pass_name` with token
   * `transform_id`.
   * @param pass_name Non-empty UTF-8 transform pass name.
   * @param transform_id Non-zero transform identifier word.
   * @param out Output `XlaTransform` receiving RAII ownership.
   * @return `Status` indicating registration success or failure.
   */
  [[nodiscard]] static Status register_pass(std::string_view pass_name,
                                            size_t transform_id,
                                            XlaTransform *out) noexcept;

  /**
   * @brief Queries the number of currently registered XLA transforms via
   * `PJRT_XlaTransform_List`.
   * @return Count of registered XLA transforms.
   */
  [[nodiscard]] static size_t registered_count() noexcept;

  /**
   * @brief Returns the registered transform pass name (`""` if unregistered).
   * @return Pass name string view.
   */
  [[nodiscard]] std::string_view name() const noexcept;

private:
  /** @brief Registered transform pass name (`""` when inactive). */
  std::string name_;
};

/** @brief Type alias for `EmbeddingEngine` (`SparseCoreEngine`). */
using SparseCoreEngine = EmbeddingEngine;

/**
 * @brief Strongly-typed C++20 wrapper for registering OpenXLA Typed FFI v0.2
 * `XLA_FFI_Handler` custom call targets (`FfiRegistry`).
 */
class FfiRegistry {
public:
  /**
   * @brief Registers an OpenXLA Typed FFI v0.2 `XLA_FFI_Handler` callback under
   * `target_name` (`libtpu::register_ffi_handler`).
   * @param target_name Null-terminated UTF-8 custom-call target name.
   * @param handler Function pointer matching `XLA_FFI_Handler`.
   * @return `Status` indicating registration success or failure.
   */
  [[nodiscard]] static Status
  register_handler(const char *target_name, XLA_FFI_Handler handler) noexcept;
};

/**
 * @brief Strongly-typed C++20 move-only RAII wrapper over
 * `DistributedCoordinator` (`libtpu_rs_coordinator_*`).
 */
class Coordinator {
public:
  /**
   * @brief Creates a new in-memory `Coordinator` via
   * `libtpu_rs_coordinator_create`.
   */
  Coordinator() noexcept;

  /**
   * @brief Destroys the underlying coordinator handle via
   * `libtpu_rs_coordinator_destroy`.
   */
  ~Coordinator() noexcept;

  /**
   * @brief Deleted copy constructor.
   * @param other Other coordinator.
   */
  Coordinator(const Coordinator &other) = delete;

  /**
   * @brief Deleted copy assignment operator.
   * @param other Other coordinator.
   * @return Reference to this coordinator.
   */
  Coordinator &operator=(const Coordinator &other) = delete;

  /**
   * @brief Move constructor transferring ownership of the coordinator handle.
   * @param other Rvalue coordinator to move from.
   */
  Coordinator(Coordinator &&other) noexcept;

  /**
   * @brief Move assignment operator transferring ownership of the coordinator
   * handle.
   * @param other Rvalue coordinator to move from.
   * @return Reference to this coordinator.
   */
  Coordinator &operator=(Coordinator &&other) noexcept;

  /**
   * @brief Inserts a key-value entry into this coordinator via
   * `libtpu_rs_coordinator_put_kv`.
   * @param key Null-terminated UTF-8 key string.
   * @param value UTF-8 value string.
   * @return `Status` indicating completion status.
   */
  [[nodiscard]] Status put_key_value(const char *key,
                                     const std::string &value) noexcept;

  /**
   * @brief Looks up a key-value entry from this coordinator via
   * `libtpu_rs_coordinator_get_kv`.
   * @param key Null-terminated UTF-8 key string.
   * @return Value string (or `""` if not found).
   */
  [[nodiscard]] std::string get_key_value(const char *key) const noexcept;

  /**
   * @brief Invokes one of the 19 `tensorflow.CoordinationService` RPC methods
   * using 5-byte gRPC Length-Prefixed-Message framing via
   * `libtpu_rs_coordinator_invoke_grpc_method`.
   * @param grpc_path Null-terminated HTTP/2 gRPC method path.
   * @param req_frame 5-byte gRPC-framed request message bytes.
   * @return 5-byte gRPC-framed response message bytes (or `""` on error).
   */
  [[nodiscard]] std::string
  invoke_grpc_method(const char *grpc_path,
                     const std::string &req_frame) const noexcept;

private:
  /** @brief Owned coordinator handle pointer. */
  void *handle_;
};

/**
 * @brief Emits a canonical `proto3` `.proto` schema definition string from the
 * compiled Rust protobuf descriptor for `full_message_name`.
 * @param full_message_name Null-terminated fully-qualified protobuf message
 * name (e.g., `"xla.TileProto"`).
 * @return Canonical `.proto` schema text, or `""` if `full_message_name` is
 * unknown.
 */
[[nodiscard]] std::string
emit_proto_schema(const char *full_message_name) noexcept;

/**
 * @brief Disassembles a `LoadedExecutable` into a multi-line `DeepSea` LLO
 * assembly listing (`libtpu_rs_disassemble_executable_llo`).
 * @param executable Reference to a `LoadedExecutable`.
 * @return Multi-line `DeepSea` LLO assembly string (or `""` if uninitialized).
 */
[[nodiscard]] std::string
disassemble_executable_llo(const LoadedExecutable &executable) noexcept;

/**
 * @brief Decodes a raw or Riegeli-framed `asic_sw.CoreDump` payload into
 * canonical JSON (`libtpu_rs_read_core_dump`).
 * @param raw_bytes Pointer to raw or Riegeli-framed `CoreDump` bytes.
 * @param raw_len Byte length of `raw_bytes`.
 * @return Canonical JSON string (or `""` on invalid input).
 */
[[nodiscard]] std::string read_core_dump_json(const uint8_t *raw_bytes,
                                              size_t raw_len) noexcept;

/**
 * @brief Decodes a raw or Riegeli-framed `AllCoreStateSummaries` payload into
 * canonical JSON (`libtpu_rs_read_stall_summaries`).
 * @param raw_bytes Pointer to raw or Riegeli-framed `AllCoreStateSummaries`
 * bytes.
 * @param raw_len Byte length of `raw_bytes`.
 * @return Canonical JSON string (or `""` on invalid input).
 */
[[nodiscard]] std::string read_stall_summaries_json(const uint8_t *raw_bytes,
                                                    size_t raw_len) noexcept;

/**
 * @brief Decodes a raw or Riegeli-framed `CompilerMetadata` payload into
 * canonical JSON (`libtpu_rs_read_compiler_metadata`).
 * @param raw_bytes Pointer to raw or Riegeli-framed `CompilerMetadata` bytes.
 * @param raw_len Byte length of `raw_bytes`.
 * @return Canonical JSON string (or `""` on invalid input).
 */
[[nodiscard]] std::string read_compiler_metadata_json(const uint8_t *raw_bytes,
                                                      size_t raw_len) noexcept;

/**
 * @brief Registers an OpenXLA Typed FFI v0.2 `XLA_FFI_Handler` callback under
 * `target_name` (`libtpu_rs_register_ffi_handler`).
 * @param target_name Null-terminated UTF-8 custom-call target name.
 * @param handler Function pointer matching `XLA_FFI_Handler`.
 * @return `Status` indicating registration success or failure.
 */
[[nodiscard]] Status register_ffi_handler(const char *target_name,
                                          XLA_FFI_Handler handler) noexcept;

/**
 * @brief Formats a human-readable physical register allocation and `VMEM` spill
 * summary for `executable` (`libtpu_rs_inspect_register_allocation`).
 * @param executable Reference to a `LoadedExecutable`.
 * @return Register allocation summary string (or `""` if uninitialized).
 */
[[nodiscard]] std::string
inspect_register_allocation(const LoadedExecutable &executable) noexcept;

/**
 * @brief Serializes the wire-compatible `xla.BufferAssignmentProto` for
 * `executable` (`libtpu_rs_executable_buffer_assignment_proto`).
 * @param executable Reference to a `LoadedExecutable`.
 * @return Serialized `BufferAssignmentProto` bytes (or `""` if null).
 */
[[nodiscard]] std::string
executable_buffer_assignment_proto(const LoadedExecutable &executable) noexcept;

/**
 * @brief Formats a canonical hardware chip configuration summary for the active
 * TPU generation (`libtpu_rs_query_chip_config_summary`).
 * @return Hardware chip configuration summary string.
 */
[[nodiscard]] std::string query_chip_config_summary() noexcept;

/**
 * @brief Computes the shortest 3D Torus optical ICI hop count between two chip
 * coordinates (`libtpu_rs_compute_ici_route`).
 * @param src_x Source X chip coordinate.
 * @param src_y Source Y chip coordinate.
 * @param src_z Source Z chip coordinate.
 * @param dst_x Destination X chip coordinate.
 * @param dst_y Destination Y chip coordinate.
 * @param dst_z Destination Z chip coordinate.
 * @param wrap_around Whether twisted-torus wrap-around links are enabled.
 * @return Shortest hop count along the 3D Torus mesh.
 */
[[nodiscard]] uint32_t compute_ici_route(uint32_t src_x, uint32_t src_y,
                                         uint32_t src_z, uint32_t dst_x,
                                         uint32_t dst_y, uint32_t dst_z,
                                         bool wrap_around = true) noexcept;

/**
 * @brief Resolves a hierarchical `DeepSea` CSR path in the 13,261+ CSR catalog
 * (`libtpu_rs_lookup_csr_by_path`).
 * @param path Null-terminated hierarchical CSR path string.
 * @return Physical BAR0 MMIO byte offset, or `UINT64_MAX` if not found.
 */
[[nodiscard]] uint64_t lookup_csr_by_path(const char *path) noexcept;

/**
 * @brief Resolves a physical BAR0 MMIO byte offset in the 13,261+ CSR catalog
 * (`libtpu_rs_lookup_csr_by_offset`).
 * @param byte_offset Physical BAR0 MMIO byte offset.
 * @return Canonical hierarchical CSR register path (or `""` if not found).
 */
[[nodiscard]] std::string lookup_csr_by_offset(uint64_t byte_offset) noexcept;

/**
 * @brief Encodes a textual MLIR module into a standard upstream `ML\xefR`
 * bytecode container and compiles it into `executable_out`
 * (`libtpu_rs_compile_standard_mlir_bytecode`).
 * @param client Reference to an active `Client`.
 * @param mlir_source Null-terminated UTF-8 MLIR module text.
 * @param executable_out Output `LoadedExecutable` receiving the compiled
 * program.
 * @return `Status` indicating compilation success or failure.
 */
[[nodiscard]] Status
compile_standard_mlir_bytecode(const Client &client, const char *mlir_source,
                               LoadedExecutable *executable_out) noexcept;

/**
 * @brief Collects serialized `tensorflow.ProfileToolData` bytes for `tool_name`
 * (`libtpu_rs_profiler_collect_tool_data`).
 * @param tool_name Null-terminated tool name (e.g., `"trace_viewer.json"`,
 * `"input_pipeline.pb"`).
 * @return Serialized tool data payload bytes (or `""` if null).
 */
[[nodiscard]] std::string
collect_profiler_tool_data(const char *tool_name) noexcept;

/**
 * @brief Verifies all 293 embedded `protodesc_cold` descriptor catalog mappings
 * (`libtpu_rs_verify_all_293_protodesc_catalog`).
 * @return Verified catalog entry count (`293`).
 */
[[nodiscard]] size_t verify_protodesc_293_catalog() noexcept;

/**
 * @brief Executes a compiled `LoadedExecutable` on a dual-`TensorCore` +
 * quad-`SparseCore` `MultiCoreChipVmState` (`libtpu_rs_multicore_vm_execute`).
 * @param executable Reference to a compiled `LoadedExecutable`.
 * @param core0_in Pointer to `tc_0` input bytes.
 * @param core0_len Byte length of `core0_in`.
 * @param core1_in Pointer to `tc_1` input bytes.
 * @param core1_len Byte length of `core1_in`.
 * @param out_core0 Destination buffer receiving `tc_0` output bytes.
 * @param max_out0 Capacity of `out_core0` in bytes.
 * @param out_sparse_lookups Optional output pointer receiving completed
 * `SparseCore` lookup count.
 * @return `Status` indicating execution success or failure.
 */
[[nodiscard]] Status
execute_multicore_vm(const LoadedExecutable &executable,
                     const uint8_t *core0_in, size_t core0_len,
                     const uint8_t *core1_in, size_t core1_len,
                     uint8_t *out_core0, size_t max_out0,
                     uint64_t *out_sparse_lookups = nullptr) noexcept;

/**
 * @brief Assembles a multi-line `DeepSea` LLO VLIW text listing into 64-byte
 * `IMEM` binary words (`libtpu_assemble_llo_vliw`).
 * @param listing Null-terminated UTF-8 `DeepSea` LLO VLIW assembly text.
 * @return Assembled `IMEM` bytes as a `std::string` (or `""` on syntax error).
 */
[[nodiscard]] std::string assemble_llo_vliw(const char *listing) noexcept;

/**
 * @brief Disassembles 64-byte `IMEM` binary words into a canonical `DeepSea`
 * LLO VLIW text listing (`libtpu_disassemble_llo_vliw`).
 * @param imem_bytes Pointer to 64-byte-aligned `IMEM` bundle words.
 * @param imem_len Byte length of `imem_bytes`.
 * @return Disassembled LLO VLIW text listing (or `""` if `imem_len < 64`).
 */
[[nodiscard]] std::string disassemble_llo_vliw(const uint8_t *imem_bytes,
                                               size_t imem_len) noexcept;

/**
 * @brief Dispatches a wire-encoded `HostCommandEnvelopeProto` on the TPU
 * continuation queue (`libtpu_rs_service_host_command`).
 * @param envelope_bytes Pointer to wire-encoded `HostCommandEnvelopeProto`
 * bytes.
 * @param envelope_len Byte length of `envelope_bytes`.
 * @param out_ack_sync Output pointer receiving the acknowledged BAR0 `SyncFlag`
 * value.
 * @return `Status` indicating continuation servicing success or failure.
 */
[[nodiscard]] Status service_host_command(const uint8_t *envelope_bytes,
                                          size_t envelope_len,
                                          uint64_t *out_ack_sync) noexcept;

/**
 * @brief Returns a formatted summary combining the LLO VLIW bundle schedule,
 * physical register allocation, and 3D ICI optical routing hop count for a
 * compiled `LoadedExecutable`.
 * @param executable Reference to a compiled `LoadedExecutable`.
 * @return Summary string (or `""` if `executable` is null).
 */
[[nodiscard]] std::string
query_llo_schedule_summary(const LoadedExecutable &executable) noexcept;

/**
 * @brief Runs HLO rematerialization and input-output buffer donation alias
 * analysis on `executable` (`libtpu_rs_query_rematerialization_report`).
 * @param executable Reference to a compiled `LoadedExecutable`.
 * @param memory_limit_bytes Target peak memory budget in bytes (`>= 256`).
 * @return Formatted rematerialization and buffer donation summary string (or
 * `""` if `executable` is null).
 */
[[nodiscard]] std::string
query_rematerialization_report(const LoadedExecutable &executable,
                               uint64_t memory_limit_bytes) noexcept;

/**
 * @brief Executes the lowered `BarnacoreExecutableProto` `SparseCore` (`SCS` /
 * `TAC` / `TEC`) embedding program for `executable`
 * (`libtpu_rs_execute_barnacore_program`).
 * @param executable Reference to a compiled `LoadedExecutable`.
 * @param optimizer_algorithm `SparseCoreOptimizer` ordinal (`0..=17`).
 * @param out_sparse_ops Output pointer receiving the executed sparse operation
 * count.
 * @return `Status` indicating execution success or failure.
 */
[[nodiscard]] Status
execute_barnacore_program(const LoadedExecutable &executable,
                          int32_t optimizer_algorithm,
                          uint64_t *out_sparse_ops) noexcept;

/** @brief Canonical RAII alias for `Topology` (`TopologyDescription`). */
using TopologyDescription = Topology;

/** @brief Canonical RAII alias for `Communicator` (`CollectiveCommunicator`).
 */
using CollectiveCommunicator = Communicator;

/** @brief Canonical RAII alias for `FfiRegistry` (`FfiCustomCallRegistry`). */
using FfiCustomCallRegistry = FfiRegistry;

/**
 * @brief Move-only RAII wrapper over `GetPjrtApi()` (`PJRT_Plugin_Initialize` &
 * `PJRT_Plugin_Attributes`).
 */
class Plugin {
public:
  /**
   * @brief Binds to `GetPjrtApi()` and invokes `PJRT_Plugin_Initialize`.
   */
  Plugin() noexcept;

  /**
   * @brief Destroys the `Plugin` handle.
   */
  ~Plugin() noexcept;

  /**
   * @brief Deleted copy constructor.
   * @param other Other plugin instance.
   */
  Plugin(const Plugin &other) = delete;

  /**
   * @brief Deleted copy assignment operator.
   * @param other Other plugin instance.
   * @return Reference to this plugin.
   */
  Plugin &operator=(const Plugin &other) = delete;

  /**
   * @brief Move constructor transferring `Plugin` ownership.
   * @param other Rvalue plugin to move from.
   */
  Plugin(Plugin &&other) noexcept;

  /**
   * @brief Move assignment operator transferring `Plugin` ownership.
   * @param other Rvalue plugin to move from.
   * @return Reference to this plugin.
   */
  Plugin &operator=(Plugin &&other) noexcept;

  /**
   * @brief Queries the number of plugin-level `PJRT_NamedValue` attributes.
   * @return Number of plugin attributes (`>= 1`).
   */
  [[nodiscard]] size_t attribute_count() const noexcept;

  /**
   * @brief Returns the underlying `const PJRT_Api*` vtable pointer.
   * @return Non-null `const PJRT_Api*` pointer (or `nullptr` if moved-from).
   */
  [[nodiscard]] const PJRT_Api *raw() const noexcept;

private:
  /** @brief Non-owning pointer to static `PJRT_Api` vtable. */
  const PJRT_Api *api_;
};

/**
 * @brief Move-safe strongly-typed C++20 wrapper over `PJRT_DeviceDescription*`.
 */
class DeviceDescription {
public:
  /**
   * @brief Constructs a `DeviceDescription` view over `handle`.
   * @param handle Raw `const PJRT_DeviceDescription*` (defaults to `nullptr`).
   */
  explicit DeviceDescription(
      const PJRT_DeviceDescription *handle = nullptr) noexcept;

  /**
   * @brief Deleted copy constructor.
   * @param other Other device description.
   */
  DeviceDescription(const DeviceDescription &other) = delete;

  /**
   * @brief Deleted copy assignment operator.
   * @param other Other device description.
   * @return Reference to this device description.
   */
  DeviceDescription &operator=(const DeviceDescription &other) = delete;

  /**
   * @brief Move constructor transferring the `PJRT_DeviceDescription*` view.
   * @param other Rvalue device description to move from.
   */
  DeviceDescription(DeviceDescription &&other) noexcept;

  /**
   * @brief Move assignment operator transferring the `PJRT_DeviceDescription*`
   * view.
   * @param other Rvalue device description to move from.
   * @return Reference to this device description.
   */
  DeviceDescription &operator=(DeviceDescription &&other) noexcept;

  /**
   * @brief Queries `PJRT_DeviceDescription_Id`.
   * @return Global device ID (`>= 0`).
   */
  [[nodiscard]] int32_t id() const noexcept;

  /**
   * @brief Queries `PJRT_DeviceDescription_ProcessIndex`.
   * @return Host process index (`>= 0`).
   */
  [[nodiscard]] int32_t process_index() const noexcept;

  /**
   * @brief Queries `PJRT_DeviceDescription_Kind` (e.g., `"TPU v4"`).
   * @return Device kind string.
   */
  [[nodiscard]] std::string kind() const noexcept;

  /**
   * @brief Queries `PJRT_DeviceDescription_ToString`.
   * @return Human-readable device description string.
   */
  [[nodiscard]] std::string to_string() const noexcept;

private:
  /** @brief Non-owning `const PJRT_DeviceDescription*` handle. */
  const PJRT_DeviceDescription *handle_;
};

/**
 * @brief Move-only C++20 RAII wrapper over `PJRT_ExecuteContext*`.
 */
class ExecuteContext {
public:
  /**
   * @brief Creates a `PJRT_ExecuteContext*` via `PJRT_ExecuteContext_Create`.
   */
  ExecuteContext() noexcept;

  /**
   * @brief Destroys the `PJRT_ExecuteContext*` via
   * `PJRT_ExecuteContext_Destroy`.
   */
  ~ExecuteContext() noexcept;

  /**
   * @brief Deleted copy constructor.
   * @param other Other execution context.
   */
  ExecuteContext(const ExecuteContext &other) = delete;

  /**
   * @brief Deleted copy assignment operator.
   * @param other Other execution context.
   * @return Reference to this execution context.
   */
  ExecuteContext &operator=(const ExecuteContext &other) = delete;

  /**
   * @brief Move constructor transferring `PJRT_ExecuteContext*` ownership.
   * @param other Rvalue execution context to move from.
   */
  ExecuteContext(ExecuteContext &&other) noexcept;

  /**
   * @brief Move assignment operator transferring `PJRT_ExecuteContext*`
   * ownership.
   * @param other Rvalue execution context to move from.
   * @return Reference to this execution context.
   */
  ExecuteContext &operator=(ExecuteContext &&other) noexcept;

  /**
   * @brief Returns the underlying `PJRT_ExecuteContext*` handle.
   * @return Raw `PJRT_ExecuteContext*` pointer.
   */
  [[nodiscard]] PJRT_ExecuteContext *raw() const noexcept;

private:
  /** @brief Owned `PJRT_ExecuteContext*` handle. */
  PJRT_ExecuteContext *handle_;
};

/**
 * @brief Move-only C++20 RAII wrapper over `PJRT_CopyToDeviceStream*`.
 */
class CopyToDeviceStream {
public:
  /**
   * @brief Constructs a `CopyToDeviceStream` taking ownership of `handle`.
   * @param handle Raw `PJRT_CopyToDeviceStream*` (defaults to `nullptr`).
   */
  explicit CopyToDeviceStream(
      PJRT_CopyToDeviceStream *handle = nullptr) noexcept;

  /**
   * @brief Destroys the `PJRT_CopyToDeviceStream*` via
   * `PJRT_CopyToDeviceStream_Destroy`.
   */
  ~CopyToDeviceStream() noexcept;

  /**
   * @brief Deleted copy constructor.
   * @param other Other stream.
   */
  CopyToDeviceStream(const CopyToDeviceStream &other) = delete;

  /**
   * @brief Deleted copy assignment operator.
   * @param other Other stream.
   * @return Reference to this stream.
   */
  CopyToDeviceStream &operator=(const CopyToDeviceStream &other) = delete;

  /**
   * @brief Move constructor transferring `PJRT_CopyToDeviceStream*` ownership.
   * @param other Rvalue stream to move from.
   */
  CopyToDeviceStream(CopyToDeviceStream &&other) noexcept;

  /**
   * @brief Move assignment operator transferring `PJRT_CopyToDeviceStream*`
   * ownership.
   * @param other Rvalue stream to move from.
   * @return Reference to this stream.
   */
  CopyToDeviceStream &operator=(CopyToDeviceStream &&other) noexcept;

  /**
   * @brief Enqueues a host byte chunk via `PJRT_CopyToDeviceStream_AddChunk`
   * and awaits transfer completion.
   * @param chunk_bytes Span of host bytes to stream.
   * @return `Status` indicating chunk transfer result.
   */
  [[nodiscard]] Status add_chunk(std::span<const uint8_t> chunk_bytes) noexcept;

  /**
   * @brief Queries `PJRT_CopyToDeviceStream_TotalBytes`.
   * @return Total expected stream byte count.
   */
  [[nodiscard]] int64_t total_bytes() const noexcept;

  /**
   * @brief Queries `PJRT_CopyToDeviceStream_GranuleSize`.
   * @return Stream transfer granule size in bytes.
   */
  [[nodiscard]] int64_t granule_size() const noexcept;

  /**
   * @brief Queries `PJRT_CopyToDeviceStream_CurrentBytes`.
   * @return Bytes transferred so far.
   */
  [[nodiscard]] int64_t current_bytes() const noexcept;

private:
  /** @brief Owned `PJRT_CopyToDeviceStream*` handle. */
  PJRT_CopyToDeviceStream *handle_;
};

/**
 * @brief Move-only zero-copy DLPack v1.0 tensor capsule (`DlPackTensor`)
 * wrapping an exported `Buffer` device/host view.
 */
class DlPackTensor {
public:
  /**
   * @brief Exports a `DlPackTensor` view from `buffer`.
   * @param buffer Source on-device `Buffer`.
   */
  explicit DlPackTensor(const Buffer &buffer) noexcept;

  /**
   * @brief Releases any owned DLPack shape metadata.
   */
  ~DlPackTensor() noexcept;

  /**
   * @brief Deleted copy constructor.
   * @param other Other DLPack tensor.
   */
  DlPackTensor(const DlPackTensor &other) = delete;

  /**
   * @brief Deleted copy assignment operator.
   * @param other Other DLPack tensor.
   * @return Reference to this DLPack tensor.
   */
  DlPackTensor &operator=(const DlPackTensor &other) = delete;

  /**
   * @brief Move constructor transferring DLPack capsule ownership.
   * @param other Rvalue DLPack tensor to move from.
   */
  DlPackTensor(DlPackTensor &&other) noexcept;

  /**
   * @brief Move assignment operator transferring DLPack capsule ownership.
   * @param other Rvalue DLPack tensor to move from.
   * @return Reference to this DLPack tensor.
   */
  DlPackTensor &operator=(DlPackTensor &&other) noexcept;

  /**
   * @brief Returns the DLPack device type (`kDLExtDev = 12` for TPU).
   * @return DLPack device type code (`12`).
   */
  [[nodiscard]] int32_t dlpack_device_type() const noexcept;

  /**
   * @brief Returns the underlying opaque device data pointer.
   * @return Opaque device memory address (`uintptr_t`).
   */
  [[nodiscard]] uintptr_t data_address() const noexcept;

  /**
   * @brief Returns the tensor rank (`ndim`).
   * @return Number of dimensions.
   */
  [[nodiscard]] size_t ndim() const noexcept;

  /**
   * @brief Returns the exported `DataType`.
   * @return Tensor `DataType`.
   */
  [[nodiscard]] DataType dtype() const noexcept;

private:
  /** @brief Opaque device memory data address. */
  uintptr_t data_addr_;
  /** @brief Tensor rank. */
  size_t ndim_;
  /** @brief Element `DataType`. */
  DataType dtype_;
  /** @brief DLPack device type (`12` = `kDLExtDev`). */
  int32_t device_type_;
};

/** @brief Strongly-typed C++20 alias for `LibTpuPhase5Telemetry` (`88` bytes).
 */
using Phase5Telemetry = LibTpuPhase5Telemetry;

/**
 * @brief Queries an atomic `Phase5Telemetry` snapshot of hardware sequencer
 * readiness, optical ICI link health, `SparseCore` subcore utilization, and
 * `Blake3` schedule autotuner counters (`libtpu_rs_query_phase5_telemetry`).
 * @return `Result<Phase5Telemetry>` containing the `88`-byte telemetry
 * snapshot.
 */
[[nodiscard]] Result<Phase5Telemetry> query_phase5_telemetry() noexcept;

/**
 * @brief Sets and returns the active process-wide `--xla_tpu_autotune_level`
 * (`0`, `1`, or `2`) (`libtpu_rs_set_autotune_level`).
 * @param level Target autotune level (`0` = analytical, `1` = cached
 * micro-sweep, `2` = exhaustive hardware).
 * @return `Result<uint32_t>` holding the active level on success, or an
 * `INVALID_ARGUMENT` `Status` when `level > 2`.
 */
[[nodiscard]] Result<uint32_t> set_autotune_level(uint32_t level) noexcept;

/**
 * @brief Queries the active process-wide `--xla_tpu_autotune_level` (`0`, `1`,
 * or `2`) (`libtpu_rs_get_autotune_level`).
 * @return Active autotune level (`0`, `1`, or `2`).
 */
[[nodiscard]] uint32_t get_autotune_level() noexcept;

/**
 * @brief Strongly-typed C++20 `libtpu==0.0.55` (`PJRT_Api` `v0.120`,
 * `TpuRuntimeAbi` `v168`) ABI version summary (`AbiVersionInfo`).
 */
struct AbiVersionInfo {
  /** @brief Exported `PJRT_Api` major version (`0`). */
  int32_t pjrt_major;
  /** @brief Exported `PJRT_Api` minor version (`120`). */
  int32_t pjrt_minor;
  /** @brief `libtpu` release patch version (`55`). */
  uint32_t libtpu_patch;
  /** @brief `TpuRuntimeAbi` base ABI version (`168`). */
  int64_t runtime_base_abi_version;
  /** @brief `PJRT_Api` struct byte size (`1144`). */
  size_t pjrt_struct_size;
  /** @brief Semantic version string (`"0.0.55"`). */
  std::string_view version_string;
};

/**
 * @brief Queries the active `PJRT_Api` (`v0.120`), `TpuRuntimeAbi` (`v168`),
 * and `libtpu` (`0.0.55`) ABI version summary (`query_abi_version_info`).
 * @return Populated `AbiVersionInfo` structure.
 */
[[nodiscard]] AbiVersionInfo query_abi_version_info() noexcept;

/**
 * @brief Strongly-typed C++20 `libtpu==0.0.55` `stepwatch.proto`
 * `attributed_cause` enumeration (`StepwatchAttributedCause`).
 */
enum class StepwatchAttributedCause : int32_t {
  /** @brief Unspecified StepWatch cause (`0`). */
  Unspecified = LIBTPU_STEPWATCH_CAUSE_UNSPECIFIED,
  /** @brief Host compute stall (`MXLA_HOST_COMPUTE`, `1`). */
  MxlaHostCompute = LIBTPU_STEPWATCH_CAUSE_MXLA_HOST_COMPUTE,
  /** @brief Device-to-host DMA stall (`MXLA_D2H_DMA`, `2`). */
  MxlaD2hDma = LIBTPU_STEPWATCH_CAUSE_MXLA_D2H_DMA,
  /** @brief Host-to-device DMA stall (`MXLA_H2D_DMA`, `3`). */
  MxlaH2dDma = LIBTPU_STEPWATCH_CAUSE_MXLA_H2D_DMA,
  /** @brief DCN transmit stall (`MXLA_DCN_TX`, `4`). */
  MxlaDcnTx = LIBTPU_STEPWATCH_CAUSE_MXLA_DCN_TX,
  /** @brief DCN receive stall (`MXLA_DCN_RX`, `5`). */
  MxlaDcnRx = LIBTPU_STEPWATCH_CAUSE_MXLA_DCN_RX,
  /** @brief ICI collective stall (`MXLA_ICI_COLLECTIVE`, `6`). */
  MxlaIciCollective = LIBTPU_STEPWATCH_CAUSE_MXLA_ICI_COLLECTIVE,
  /** @brief SparseCore stall (`MXLA_SPARSECORE_STALL`, `7`). */
  MxlaSparsecoreStall = LIBTPU_STEPWATCH_CAUSE_MXLA_SPARSECORE_STALL,
};

/**
 * @brief Returns the canonical `0.0.55` `stepwatch.proto` `attributed_cause`
 * name for `cause` (`stepwatch_attributed_cause_name`).
 * @param cause Typed `StepwatchAttributedCause` value.
 * @return Canonical enum name `std::string_view`.
 */
[[nodiscard]] std::string_view
stepwatch_attributed_cause_name(StepwatchAttributedCause cause) noexcept;

/**
 * @brief Strongly-typed C++20 `libtpu==0.0.55` `xla.StridedGatherProto`
 * host-buffer gather descriptor (`StridedGatherSpec`).
 */
struct StridedGatherSpec {
  /** @brief Non-zero element byte width. */
  size_t element_size;
  /** @brief Logical dimension extents (`0..=6` axes). */
  std::span<const size_t> counts;
  /** @brief Starting byte offset inside `host_src`. */
  ptrdiff_t src_byte_offset;
  /** @brief Accessible window byte span inside `host_src`. */
  size_t src_byte_size;
  /** @brief Signed byte strides per logical axis. */
  std::span<const ptrdiff_t> src_byte_strides;
};

/**
 * @brief Validates and executes a `0.0.55` `StridedGatherSpec` host-buffer
 * gather into a contiguous `std::vector<uint8_t>` (`execute_strided_gather`).
 * @param spec Strongly-typed `StridedGatherSpec` gather plan.
 * @param host_src Source host allocation byte span.
 * @return `Result<std::vector<uint8_t>>` containing gathered contiguous bytes,
 * or `ErrorCode::InvalidArgument` on rank/bounds mismatch.
 */
[[nodiscard]] Result<std::vector<uint8_t>>
execute_strided_gather(const StridedGatherSpec &spec,
                       std::span<const uint8_t> host_src) noexcept;

/**
 * @brief Primary culprit worker descriptor inside a `0.0.54`
 * `MegascaleErrorDigestEvent` (`MegascaleWorkerInfo`).
 */
struct MegascaleWorkerInfo {
  /** @brief Slice-qualified worker identifier (e.g., `"slice1-task0"`). */
  std::string worker_id;
  /** @brief Worker machine hostname (e.g., `"ggcd7"`). */
  std::string hostname;
  /** @brief Logical TPU chip ID (`-1` when absent). */
  int32_t chip_id;
  /** @brief Core index on chip (`-1` when absent). */
  int32_t core_idx;
  /** @brief Physical 3D mesh location string (e.g., `"1x0x0"`). */
  std::string physical_location;
};

/**
 * @brief Faulty DCN/ICI link endpoint pair inside a `0.0.54`
 * `MegascaleErrorDigestEvent` (`MegascaleNetworkLink`).
 */
struct MegascaleNetworkLink {
  /** @brief Source worker identifier. */
  std::string src_worker_id;
  /** @brief Destination worker identifier. */
  std::string dst_worker_id;
};

/**
 * @brief Per-worker error entry inside a `0.0.54` `MegascaleErrorDigestEvent`
 * (`MegascaleWorkerError`).
 */
struct MegascaleWorkerError {
  /** @brief First reported worker error message (e.g., `"Send RPC timeout"`).
   */
  std::string error_message;
};

/**
 * @brief Strongly-typed C++20 `libtpu==0.0.54` `MegascaleErrorDigestEvent`
 * diagnostic summary (`MegascaleErrorDigestEvent`).
 */
struct MegascaleErrorDigestEvent {
  /** @brief Classified root error type (e.g., `"HANG_DETECTED"`). */
  std::string first_error_type;
  /** @brief Root cause classification (e.g., `"BAD_TPU_CHIP"`). */
  std::string potential_cause;
  /** @brief Primary culprit worker metadata. */
  MegascaleWorkerInfo primary_culprit;
  /** @brief Primary faulty network link metadata. */
  MegascaleNetworkLink primary_faulty_link;
  /** @brief Primary worker error diagnostic message. */
  MegascaleWorkerError primary_error;
  /** @brief Total count of culprit workers in the digest. */
  uint32_t culprit_worker_count;
  /** @brief Total count of faulty network links in the digest. */
  uint32_t faulty_link_count;
  /** @brief Total count of worker errors in the digest. */
  uint32_t worker_error_count;
  /** @brief Earliest error timestamp in Unix epoch milliseconds. */
  int64_t first_error_timestamp_ms;
};

/**
 * @brief Builds a serialized `0.0.54` `DeviceDebugEvent` carrying a synthetic
 * `MegascaleErrorDigestEvent` (`build_megascale_error_digest_test_event`).
 * @param is_sparse When `true`, omits culprit workers, faulty links, and error
 * lists.
 * @return `Result<std::string>` containing the protobuf wire bytes.
 */
[[nodiscard]] Result<std::string>
build_megascale_error_digest_test_event(bool is_sparse) noexcept;

/**
 * @brief Decodes a serialized `0.0.54` `DeviceDebugEvent` or
 * `MegascaleErrorDigestEvent` payload (`inspect_megascale_error_digest`).
 * @param callback_id Registered SDK debug callback handle receiving the event.
 * @param wire_bytes Contiguous protobuf wire byte span.
 * @return `Result<MegascaleErrorDigestEvent>` on success or a failure `Status`
 * if `wire_bytes` is empty or malformed.
 */
[[nodiscard]] Result<MegascaleErrorDigestEvent>
inspect_megascale_error_digest(int64_t callback_id,
                               std::span<const uint8_t> wire_bytes) noexcept;

/**
 * @brief Strongly-typed C++20 alias for the 64-byte `LibTpuGraduationTelemetry`
 * snapshot (`GraduationTelemetry`).
 */
using GraduationTelemetry = LibTpuGraduationTelemetry;

/**
 * @brief Queries the 64-byte silicon graduation, NUMA SIMD worker pool, fusion
 * pass, compilation cache, and buffer-donation telemetry snapshot
 * (`query_graduation_telemetry`).
 * @return `Result<GraduationTelemetry>` containing the live telemetry snapshot.
 */
[[nodiscard]] Result<GraduationTelemetry> query_graduation_telemetry() noexcept;

/**
 * @brief Strongly-typed C++20 alias for the 64-byte
 * `LibTpuSiliconFrontierTelemetry` snapshot (`SiliconFrontierTelemetry`).
 */
using SiliconFrontierTelemetry = LibTpuSiliconFrontierTelemetry;

/**
 * @brief Queries the 64-byte post-FLR microcode handshake, hugepage H2D
 * staging, hardware ICI ring, `SC0..SC3` COO DMA, Megatron-TP fusion, and
 * un-elided FLOPs provenance telemetry snapshot
 * (`query_silicon_frontier_telemetry`).
 * @return `Result<SiliconFrontierTelemetry>` containing the live telemetry
 * snapshot.
 */
[[nodiscard]] Result<SiliconFrontierTelemetry>
query_silicon_frontier_telemetry() noexcept;

/**
 * @brief Strongly-typed C++20 alias for the 184-byte
 * `LibTpuPmuTelemetrySnapshot` hardware `PMU` counter snapshot
 * (`PmuTelemetrySnapshot`).
 */
using PmuTelemetrySnapshot = LibTpuPmuTelemetrySnapshot;

/**
 * @brief Queries the 184-byte hardware `PMU` and systolic `XSpace` counter
 * snapshot for `device_id` (`0..64`) (`query_pmu_telemetry_snapshot`).
 * @param device_id Target logical TPU device ordinal (defaults to `0`).
 * @return `Result<PmuTelemetrySnapshot>` containing the live `PMU` snapshot on
 * success, or `ErrorCode::NotFound` when `device_id >= 64`.
 */
[[nodiscard]] Result<PmuTelemetrySnapshot>
query_pmu_telemetry_snapshot(uint32_t device_id = 0U) noexcept;

/**
 * @brief Returns the signed IEEE-1588 PTP host-to-OCS clock offset in
 * nanoseconds from `snapshot` (`pmu_ptp_clock_offset_ns`).
 * @param snapshot Sampled 184-byte `PmuTelemetrySnapshot`.
 * @return Signed PTP clock offset in nanoseconds.
 */
[[nodiscard]] constexpr int64_t
pmu_ptp_clock_offset_ns(const PmuTelemetrySnapshot &snapshot) noexcept {
  return snapshot.ptp_clock_offset_ns;
}

/**
 * @brief Returns the Optical Circuit Switch (`OCS`) global sync beacon epoch
 * from `snapshot` (`pmu_ocs_sync_epoch`).
 * @param snapshot Sampled 184-byte `PmuTelemetrySnapshot`.
 * @return Active 64-bit OCS global sync beacon epoch.
 */
[[nodiscard]] constexpr uint64_t
pmu_ocs_sync_epoch(const PmuTelemetrySnapshot &snapshot) noexcept {
  return snapshot.ocs_sync_epoch;
}

/**
 * @brief Strongly-typed C++20 alias for the 48-byte
 * `LibTpuVfioBar2PinningStats` snapshot (`VfioBar2PinningStats`).
 */
using VfioBar2PinningStats = LibTpuVfioBar2PinningStats;

/**
 * @brief Queries the 48-byte `VFIO_IOMMU_MAP_DMA` / `GASKET` BAR2 hugepage
 * pinning statistics (`query_vfio_bar2_stats`).
 * @return `Result<VfioBar2PinningStats>` containing the live BAR2 P2P pinning
 * statistics.
 */
[[nodiscard]] Result<VfioBar2PinningStats> query_vfio_bar2_stats() noexcept;

/**
 * @brief Strongly-typed C++20 alias for the 64-byte
 * `LibTpuHardwareSensorTelemetry` BAR0/GCSR sensor & `Stepwatch` snapshot
 * (`HardwareSensorTelemetry`).
 */
using HardwareSensorTelemetry = LibTpuHardwareSensorTelemetry;

/**
 * @brief Queries the 64-byte BAR0/GCSR thermal (`millicelsius`), power
 * (`milliwatts`), duty-cycle, HBM utilization, and `Stepwatch` core-state
 * snapshot for `device_id` (`0..63`) (`query_hardware_sensor_telemetry`).
 * @param device_id Target logical/physical TPU device ordinal (defaults to
 * `0`).
 * @return `Result<HardwareSensorTelemetry>` on success, or
 * `ErrorCode::NotFound` when `device_id >= 64`.
 */
[[nodiscard]] Result<HardwareSensorTelemetry>
query_hardware_sensor_telemetry(uint32_t device_id = 0U) noexcept;

/**
 * @brief Queries the process-wide 64-byte host SIMD & emulated-TPU capability
 * snapshot (`query_host_simd_capabilities`).
 * @return `Result<HostSimdCapabilities>` containing active `SimdIsaLevel`,
 * worker pool threads, virtual SPMD sub-team threads, `PackedPanelCache`
 * telemetry, and emulated HBM quota/peak bytes.
 */
[[nodiscard]] Result<HostSimdCapabilities>
query_host_simd_capabilities() noexcept;

/**
 * @brief Strongly-typed `WGSL` compute shader lowering mode matching
 * `WgslDispatchMode` (`WgslLoweringMode`, Phase 6 §9.3).
 */
enum class WgslLoweringMode : uint32_t {
  /** @brief Automatic selection (`0`). */
  Auto = 0U,
  /** @brief Ahead-of-time structured `@compute` `WGSL` kernels (`1`). */
  FusedKernels = 1U,
  /** @brief `@workgroup_size(128, 1, 1)` in-WGSL raw binary `DeepSea` VLIW &
   * `SparseCore` bitstream VM (`2`). */
  RawVliwVm = 2U,
  /** @brief `wasm32` `simd128` fallback lowering (`3`). */
  WasmSimd128 = 3U,
};

/**
 * @brief Compiles and lowers an MLIR / `StableHLO` / `VHLO` / `HLO` module into
 * serialized `libtpu.ext.WgslExecutableBundleProto` wire bytes
 * (`compile_to_wgsl_bundle_proto`, Phase 6 §9.3).
 * @param code Textual or binary MLIR / `StableHLO` / `HLO` program payload.
 * @param format Program format (`"mlir"`, `"hlo"`, or `"hlo_with_config"`).
 * @param generation Target Cloud TPU generation (defaults to
 * `TpuVersion::V6e`).
 * @param wgsl_mode Target `WgslLoweringMode` (defaults to
 * `WgslLoweringMode::Auto`).
 * @param adapter_feature_mask Bitmask of `WgpuAdapterFeatureMask` flags
 * (`1 = SHADER_F16`, `2 = TIMESTAMP_QUERY`).
 * @param num_shards Participating virtual TPU shard count (`>= 1`).
 * @return `Result<std::vector<std::byte>>` containing the serialized
 * `WgslExecutableBundleProto` bytes on success, or an error `Status`.
 */
[[nodiscard]] Result<std::vector<std::byte>> compile_to_wgsl_bundle_proto(
    std::string_view code, std::string_view format = "mlir",
    TpuVersion generation = TpuVersion::V6e,
    WgslLoweringMode wgsl_mode = WgslLoweringMode::Auto,
    uint32_t adapter_feature_mask = 0U, uint32_t num_shards = 1U) noexcept;

} // namespace libtpu

#endif // LIBTPU_HPP_
