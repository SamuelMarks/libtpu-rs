/**
 * @file libtpu.cpp
 * @brief Implementation of the strongly-typed C++20 RAII wrapper classes for
 * `libtpu-rs` driving `GetPjrtApi()`, `GetLibtpuSdkApi()`, `TpuTopology_*()`,
 * and `TpuProfiler_*()` directly via typed `PJRT_*_Args` and
 * `LibtpuSdk_*_Args` C structures.
 */

#include "libtpu.hpp"
#include <cstddef>
#include <cstdlib>
#include <cstring>

namespace libtpu {

static_assert(sizeof(PJRT_Api) == 1144, "PJRT_Api must be 1144 bytes");
static_assert(offsetof(PJRT_Api, extension_start) == 8,
              "PJRT_Api::extension_start offset");
static_assert(offsetof(PJRT_Api, pjrt_api_version) == 16,
              "PJRT_Api::pjrt_api_version offset");
static_assert(offsetof(PJRT_Api, pjrt_error_destroy) == 40,
              "PJRT_Api::pjrt_error_destroy offset");
static_assert(offsetof(PJRT_Api, pjrt_client_create) == 120,
              "PJRT_Api::pjrt_client_create offset");
static_assert(offsetof(PJRT_Api, pjrt_executable_num_outputs) == 392,
              "PJRT_Api::pjrt_executable_num_outputs offset");
static_assert(offsetof(PJRT_Api, pjrt_loaded_executable_execute) == 480,
              "PJRT_Api::pjrt_loaded_executable_execute offset");
static_assert(offsetof(PJRT_Api, pjrt_buffer_to_host_buffer) == 600,
              "PJRT_Api::pjrt_buffer_to_host_buffer offset");
static_assert(sizeof(LibtpuSdk_Api) == 144, "LibtpuSdk_Api must be 144 bytes");
static_assert(offsetof(LibtpuSdk_Api, client_create) == 32,
              "LibtpuSdk_Api::client_create offset");
static_assert(offsetof(LibtpuSdk_Api, get_metric) == 80,
              "LibtpuSdk_Api::get_metric offset");
static_assert(offsetof(LibtpuSdk_Api, unregister_debug_callback) == 136,
              "LibtpuSdk_Api::unregister_debug_callback offset");
static_assert(sizeof(TpuDriverFn) == 224, "TpuDriverFn must be 224 bytes");
static_assert(offsetof(TpuDriverFn, open) == 0, "TpuDriverFn::open offset");
static_assert(offsetof(TpuDriverFn, get_compiled_program_shape) == 56,
              "TpuDriverFn::get_compiled_program_shape offset");
static_assert(offsetof(TpuDriverFn, unload_program) == 72,
              "TpuDriverFn::unload_program offset");
static_assert(sizeof(PJRT_Client_Create_Args) == 88,
              "PJRT_Client_Create_Args must be 88 bytes");
static_assert(offsetof(PJRT_Client_Create_Args, client) == 64,
              "PJRT_Client_Create_Args::client offset");
static_assert(sizeof(PJRT_Client_BufferFromHostBuffer_Args) == 120,
              "PJRT_Client_BufferFromHostBuffer_Args must be 120 bytes");
static_assert(offsetof(PJRT_Client_BufferFromHostBuffer_Args,
                       done_with_host_buffer) == 104,
              "PJRT_Client_BufferFromHostBuffer_Args::done offset");
static_assert(offsetof(PJRT_Client_BufferFromHostBuffer_Args, buffer) == 112,
              "PJRT_Client_BufferFromHostBuffer_Args::buffer offset");
static_assert(sizeof(PJRT_LoadedExecutable_Execute_Args) == 80,
              "PJRT_LoadedExecutable_Execute_Args must be 80 bytes");
static_assert(sizeof(PJRT_Buffer_ToHostBuffer_Args) == 56,
              "PJRT_Buffer_ToHostBuffer_Args must be 56 bytes");
static_assert(sizeof(PJRT_RawBuffer_CopyRaw_Args) == 56,
              "PJRT_RawBuffer_CopyRaw_Args must be 56 bytes");
static_assert(offsetof(PJRT_RawBuffer_CopyRaw_Args, event) == 48,
              "PJRT_RawBuffer_CopyRaw_Args::event offset");
static_assert(sizeof(LibTpuPmuTelemetrySnapshot) == 184,
              "LibTpuPmuTelemetrySnapshot must be 184 bytes");
static_assert(offsetof(LibTpuPmuTelemetrySnapshot, mxu_busy_cycles) == 8,
              "LibTpuPmuTelemetrySnapshot::mxu_busy_cycles offset");
static_assert(offsetof(LibTpuPmuTelemetrySnapshot, h2d_hugepage_arena_hits) ==
                  144,
              "LibTpuPmuTelemetrySnapshot::h2d_hugepage_arena_hits offset");
static_assert(offsetof(LibTpuPmuTelemetrySnapshot, pll_frequency_khz) == 152,
              "LibTpuPmuTelemetrySnapshot::pll_frequency_khz offset");
static_assert(offsetof(LibTpuPmuTelemetrySnapshot, ring_overflow_count) == 156,
              "LibTpuPmuTelemetrySnapshot::ring_overflow_count offset");
static_assert(offsetof(LibTpuPmuTelemetrySnapshot,
                       calibrated_wall_duration_ns) == 160,
              "LibTpuPmuTelemetrySnapshot::calibrated_wall_duration_ns offset");
static_assert(offsetof(LibTpuPmuTelemetrySnapshot, ptp_clock_offset_ns) == 168,
              "LibTpuPmuTelemetrySnapshot::ptp_clock_offset_ns offset");
static_assert(offsetof(LibTpuPmuTelemetrySnapshot, ocs_sync_epoch) == 176,
              "LibTpuPmuTelemetrySnapshot::ocs_sync_epoch offset");
static_assert(sizeof(LibTpuVfioBar2PinningStats) == 48,
              "LibTpuVfioBar2PinningStats must be 48 bytes");
static_assert(offsetof(LibTpuVfioBar2PinningStats, pinned_bytes_total) == 16,
              "LibTpuVfioBar2PinningStats::pinned_bytes_total offset");

/**
 * @brief Constructs a `std::string` safely when `ptr` may be `nullptr` or
 * `len == 0`.
 * @param ptr Optional byte pointer.
 * @param len Byte length of `ptr`.
 * @return Constructed `std::string` (or `""` if `ptr == nullptr || len == 0`).
 */
static std::string make_safe_string(const char *ptr, size_t len) noexcept {
  if (ptr == nullptr) {
    return "";
  }
  return std::string(ptr, len);
}

float find_named_float_property(const PJRT_NamedValue *properties,
                                size_t num_properties,
                                std::string_view target_name) noexcept {
  if (properties == nullptr) {
    return 0.0F;
  }
  for (size_t i = 0; i < num_properties; ++i) {
    const std::string prop_name =
        make_safe_string(properties[i].name, properties[i].name_size);
    if (prop_name == target_name) {
      const uint32_t raw_bits =
          static_cast<uint32_t>(properties[i].value_payload);
      float val = 0.0F;
      std::memcpy(&val, &raw_bits, sizeof(float));
      return val;
    }
  }
  return 0.0F;
}

/**
 * @brief Destroys an ignored `PJRT_Error*` handle (`nullptr` is a safe no-op).
 * @param err Optional `PJRT_Error*` returned by a PJRT C API call.
 */
static void pjrt_ignore_error(PJRT_Error *err) noexcept {
  PJRT_Error_Destroy_Args del_args{sizeof(PJRT_Error_Destroy_Args), nullptr,
                                   err};
  GetPjrtApi()->pjrt_error_destroy(&del_args);
}

/**
 * @brief Destroys an ignored `LibtpuSdk_Error*` handle (`nullptr` is a safe
 * no-op).
 * @param api Non-null `LibtpuSdk_Api` vtable pointer.
 * @param err Optional `LibtpuSdk_Error*` returned by a `LibtpuSdk` C API call.
 */
static void sdk_ignore_error(const LibtpuSdk_Api *api,
                             LibtpuSdk_Error *err) noexcept {
  LibtpuSdk_Error_Destroy_Args del_args{err};
  api->error_destroy(&del_args);
}

/**
 * @brief Converts a `PJRT_Error*` returned by a `GetPjrtApi()` slot into a
 * `Status` (querying both `PJRT_Error_GetCode` and `PJRT_Error_Message`) and
 * frees `err`.
 * @param err Pointer to `PJRT_Error` (or `nullptr` on success).
 * @return `Status` representing success (`0`) or the queried `PJRT_Error_Code`
 * and message.
 */
static Status pjrt_error_to_status(PJRT_Error *err) noexcept {
  if (err == nullptr) {
    return Status(LibTpuCStatus{0, nullptr}, "");
  }
  PJRT_Error_GetCode_Args code_args{sizeof(PJRT_Error_GetCode_Args), nullptr,
                                    err, 0, 0};
  pjrt_ignore_error(GetPjrtApi()->pjrt_error_get_code(&code_args));

  PJRT_Error_Message_Args msg_args{sizeof(PJRT_Error_Message_Args), nullptr,
                                   err, nullptr, 0};
  GetPjrtApi()->pjrt_error_message(&msg_args);

  std::string owned_msg =
      make_safe_string(msg_args.message, msg_args.message_size);

  PJRT_Error_Destroy_Args del_args{sizeof(PJRT_Error_Destroy_Args), nullptr,
                                   err};
  GetPjrtApi()->pjrt_error_destroy(&del_args);
  return Status(LibTpuCStatus{code_args.code, nullptr},
                static_cast<std::string &&>(owned_msg));
}

Status::Status(LibTpuCStatus raw, std::string msg_str) noexcept
    : raw_(raw), msg_str_(static_cast<std::string &&>(msg_str)) {}

Status::~Status() noexcept { libtpu_rs_status_free(raw_); }

Status::Status(Status &&other) noexcept
    : raw_(other.raw_), msg_str_(static_cast<std::string &&>(other.msg_str_)) {
  other.raw_.code = 0;
  other.raw_.message = nullptr;
}

Status &Status::operator=(Status &&other) noexcept {
  LibTpuCStatus next = other.raw_;
  std::string next_msg = static_cast<std::string &&>(other.msg_str_);
  other.raw_.code = 0;
  other.raw_.message = nullptr;
  libtpu_rs_status_free(raw_);
  raw_ = next;
  msg_str_ = static_cast<std::string &&>(next_msg);
  return *this;
}

bool Status::is_ok() const noexcept { return raw_.code == 0; }

int32_t Status::code() const noexcept { return raw_.code; }

ErrorCode Status::error_code() const noexcept {
  if (raw_.code >= 0 && raw_.code <= 16) {
    return static_cast<ErrorCode>(raw_.code);
  }
  return ErrorCode::Unknown;
}

const char *Status::message() const noexcept { return msg_str_.c_str(); }

SiliconErrorKind Status::silicon_error_kind() const noexcept {
  struct PrefixEntry {
    std::string_view prefix;
    SiliconErrorKind kind;
  };
  static constexpr PrefixEntry kTable[8] = {
      {"VFIO container/group attach failed",
       SiliconErrorKind::VfioContainerAttach},
      {"VFIO region map error", SiliconErrorKind::VfioRegionMap},
      {"Physical HIB/PLL/GCSR bring-up error",
       SiliconErrorKind::PhysicalHibBringUp},
      {"Physical HBM DMA engine error", SiliconErrorKind::PhysicalHbmDmaEngine},
      {"DeepSea hardware ISA encode error",
       SiliconErrorKind::DeepseaHardwareIsaEncode},
      {"Executable relocation segment error",
       SiliconErrorKind::ExecutableRelocationSegment},
      {"Hardware ASIC trap", SiliconErrorKind::HardwareAsicTrap},
      {"Physical ICI optical fabric error",
       SiliconErrorKind::PhysicalIciFabric},
  };
  const std::string_view view(msg_str_);
  for (size_t i = 0; i < 8U; ++i) {
    if (view.starts_with(kTable[i].prefix)) {
      return kTable[i].kind;
    }
  }
  return SiliconErrorKind::None;
}

Buffer::Buffer(PJRT_Buffer *handle) noexcept : handle_(handle) {}

Buffer::~Buffer() noexcept {
  PJRT_Buffer_Destroy_Args args{sizeof(PJRT_Buffer_Destroy_Args), nullptr,
                                handle_};
  pjrt_ignore_error(GetPjrtApi()->pjrt_buffer_destroy(&args));
}

Buffer::Buffer(Buffer &&other) noexcept : handle_(other.handle_) {
  other.handle_ = nullptr;
}

Buffer &Buffer::operator=(Buffer &&other) noexcept {
  PJRT_Buffer *next = other.handle_;
  other.handle_ = nullptr;
  PJRT_Buffer_Destroy_Args args{sizeof(PJRT_Buffer_Destroy_Args), nullptr,
                                handle_};
  pjrt_ignore_error(GetPjrtApi()->pjrt_buffer_destroy(&args));
  handle_ = next;
  return *this;
}

Status Buffer::to_host(uint8_t *host_dst, size_t len) const noexcept {
  PJRT_Buffer_ToHostBuffer_Args args{sizeof(PJRT_Buffer_ToHostBuffer_Args),
                                     nullptr,
                                     handle_,
                                     nullptr,
                                     host_dst,
                                     len,
                                     nullptr};
  Status st =
      pjrt_error_to_status(GetPjrtApi()->pjrt_buffer_to_host_buffer(&args));
  Event ev_guard(args.event);
  return st;
}

Status Buffer::to_host(std::span<uint8_t> host_dst) const noexcept {
  return to_host(host_dst.data(), host_dst.size());
}

size_t Buffer::rank() const noexcept {
  PJRT_Buffer_Dimensions_Args args{sizeof(PJRT_Buffer_Dimensions_Args), nullptr,
                                   handle_, nullptr, 0};
  pjrt_ignore_error(GetPjrtApi()->pjrt_buffer_dimensions(&args));
  return args.num_dims;
}

int64_t Buffer::dimension(size_t axis) const noexcept {
  PJRT_Buffer_Dimensions_Args args{sizeof(PJRT_Buffer_Dimensions_Args), nullptr,
                                   handle_, nullptr, 0};
  pjrt_ignore_error(GetPjrtApi()->pjrt_buffer_dimensions(&args));
  return axis < args.num_dims ? args.dims[axis] : -1;
}

DataType Buffer::element_type() const noexcept {
  PJRT_Buffer_ElementType_Args args{sizeof(PJRT_Buffer_ElementType_Args),
                                    nullptr, handle_, 0, 0};
  pjrt_ignore_error(GetPjrtApi()->pjrt_buffer_element_type(&args));
  return static_cast<DataType>(args.type);
}

size_t Buffer::tile_count() const noexcept {
  PJRT_Buffer_GetMemoryLayout_Args args{
      sizeof(PJRT_Buffer_GetMemoryLayout_Args),
      nullptr,
      handle_,
      {0, nullptr, 0, nullptr, nullptr, 0, nullptr, nullptr, 0, 0}};
  pjrt_ignore_error(GetPjrtApi()->pjrt_buffer_get_memory_layout(&args));
  return args.layout.num_tiles;
}

Status Buffer::copy_to_device(PJRT_Client *client, uint32_t dst_device_id,
                              Buffer *out_buffer) const noexcept {
  PJRT_Client_LookupDevice_Args look_args{
      sizeof(PJRT_Client_LookupDevice_Args), nullptr, client,
      static_cast<int32_t>(dst_device_id),   0,       nullptr};
  PJRT_Error *err = GetPjrtApi()->pjrt_client_lookup_device(&look_args);
  if (err == nullptr) {
    PJRT_Buffer_CopyToDevice_Args cp_args{sizeof(PJRT_Buffer_CopyToDevice_Args),
                                          nullptr, handle_, look_args.device,
                                          nullptr};
    err = GetPjrtApi()->pjrt_buffer_copy_to_device(&cp_args);
    *out_buffer = Buffer(cp_args.dst_buffer);
  }
  return pjrt_error_to_status(err);
}

bool Buffer::is_deleted() const noexcept {
  return libtpu_rs_buffer_is_deleted(handle_);
}

const PJRT_Buffer *Buffer::raw() const noexcept { return handle_; }

PJRT_Buffer *Buffer::raw_mut() noexcept { return handle_; }

LoadedExecutable::LoadedExecutable(PJRT_LoadedExecutable *handle) noexcept
    : handle_(handle) {}

LoadedExecutable::~LoadedExecutable() noexcept {
  PJRT_LoadedExecutable_Destroy_Args args{
      sizeof(PJRT_LoadedExecutable_Destroy_Args), nullptr, handle_};
  pjrt_ignore_error(GetPjrtApi()->pjrt_loaded_executable_destroy(&args));
}

LoadedExecutable::LoadedExecutable(LoadedExecutable &&other) noexcept
    : handle_(other.handle_) {
  other.handle_ = nullptr;
}

LoadedExecutable &
LoadedExecutable::operator=(LoadedExecutable &&other) noexcept {
  PJRT_LoadedExecutable *next = other.handle_;
  other.handle_ = nullptr;
  PJRT_LoadedExecutable_Destroy_Args args{
      sizeof(PJRT_LoadedExecutable_Destroy_Args), nullptr, handle_};
  pjrt_ignore_error(GetPjrtApi()->pjrt_loaded_executable_destroy(&args));
  handle_ = next;
  return *this;
}

Status LoadedExecutable::execute(uint32_t device_id,
                                 const PJRT_Buffer *const *inputs,
                                 size_t num_inputs, PJRT_Buffer **outputs_out,
                                 size_t num_outputs) const noexcept {
  (void)num_outputs;
  PJRT_LoadedExecutable_AddressableDevices_Args dev_args{
      sizeof(PJRT_LoadedExecutable_AddressableDevices_Args), nullptr, handle_,
      nullptr, 0};
  pjrt_ignore_error(
      GetPjrtApi()->pjrt_loaded_executable_addressable_devices(&dev_args));
  if (static_cast<size_t>(device_id) >= dev_args.num_addressable_devices) {
    return Status(
        LibTpuCStatus{static_cast<int32_t>(ErrorCode::NotFound), nullptr},
        "Device ordinal out of range");
  }
  PJRT_Device *target_dev = dev_args.addressable_devices[device_id];
  const PJRT_Buffer *const *arg_lists[1] = {inputs};
  PJRT_Buffer **out_lists[1] = {outputs_out};
  PJRT_LoadedExecutable_Execute_Args ex_args{
      sizeof(PJRT_LoadedExecutable_Execute_Args),
      nullptr,
      handle_,
      nullptr,
      arg_lists,
      1U,
      num_inputs,
      out_lists,
      nullptr,
      target_dev};
  return pjrt_error_to_status(
      GetPjrtApi()->pjrt_loaded_executable_execute(&ex_args));
}

Status LoadedExecutable::execute_with_options(
    uint32_t device_id, std::span<const PJRT_Buffer *const> inputs,
    std::span<const int64_t> non_donatable_indices,
    std::span<PJRT_Buffer *> outputs_out) const noexcept {
  LibTpuCStatus st = libtpu_rs_execute_with_options(
      handle_, device_id, inputs.data(), inputs.size(),
      non_donatable_indices.data(), non_donatable_indices.size(),
      outputs_out.data(), outputs_out.size());
  return Status(st, "");
}

Status LoadedExecutable::execute_binary(uint32_t device_id,
                                        const Buffer &input0,
                                        const Buffer &input1,
                                        Buffer *output_out) const noexcept {
  const PJRT_Buffer *inputs[2] = {input0.raw(), input1.raw()};
  PJRT_Buffer *out_raw = nullptr;
  Status st = execute(device_id, inputs, 2, &out_raw, 1);
  if (st.is_ok()) {
    *output_out = Buffer(out_raw);
  }
  return st;
}

Status LoadedExecutable::execute_sharded(
    const PJRT_Buffer *const *const *arg_lists, size_t num_devices,
    size_t num_args, PJRT_Buffer **const *output_lists) const noexcept {
  PJRT_LoadedExecutable_Execute_Args ex_args{
      sizeof(PJRT_LoadedExecutable_Execute_Args),
      nullptr,
      handle_,
      nullptr,
      arg_lists,
      num_devices,
      num_args,
      output_lists,
      nullptr,
      nullptr};
  return pjrt_error_to_status(
      GetPjrtApi()->pjrt_loaded_executable_execute(&ex_args));
}

size_t LoadedExecutable::cost_analysis_property_count() const noexcept {
  PJRT_LoadedExecutable_GetExecutable_Args get_ex_args{
      sizeof(PJRT_LoadedExecutable_GetExecutable_Args), nullptr, handle_,
      nullptr};
  pjrt_ignore_error(
      GetPjrtApi()->pjrt_loaded_executable_get_executable(&get_ex_args));
  Executable exec_guard(get_ex_args.executable);
  PJRT_Executable_GetCostAnalysis_Args cost_args{
      sizeof(PJRT_Executable_GetCostAnalysis_Args), nullptr, exec_guard.raw(),
      nullptr, 0};
  pjrt_ignore_error(
      GetPjrtApi()->pjrt_executable_get_cost_analysis(&cost_args));
  return cost_args.num_properties;
}

Status LoadedExecutable::serialize(uint8_t *out_bytes, size_t max_len,
                                   size_t *out_len) const noexcept {
  PJRT_LoadedExecutable_GetExecutable_Args get_ex_args{
      sizeof(PJRT_LoadedExecutable_GetExecutable_Args), nullptr, handle_,
      nullptr};
  pjrt_ignore_error(
      GetPjrtApi()->pjrt_loaded_executable_get_executable(&get_ex_args));
  Executable exec_guard(get_ex_args.executable);
  PJRT_Executable_Serialize_Args ser_args{
      sizeof(PJRT_Executable_Serialize_Args),
      nullptr,
      exec_guard.raw(),
      nullptr,
      0,
      nullptr,
      nullptr};
  pjrt_ignore_error(GetPjrtApi()->pjrt_executable_serialize(&ser_args));
  const uint8_t *src =
      reinterpret_cast<const uint8_t *>(ser_args.serialized_bytes);
  size_t len = ser_args.serialized_bytes_size;
  *out_len = len;
  size_t copy_len = max_len < len ? max_len : len;
  for (size_t i = 0; i < copy_len; ++i) {
    out_bytes[i] = src[i];
  }
  ser_args.serialized_executable_deleter(ser_args.serialized_executable);
  if (max_len < len) {
    return Status(
        LibTpuCStatus{static_cast<int32_t>(ErrorCode::ResourceExhausted),
                      nullptr},
        "Serialize output buffer too small");
  }
  return Status(LibTpuCStatus{0, nullptr}, "");
}

size_t LoadedExecutable::fingerprint(char *out_buf,
                                     size_t buf_len) const noexcept {
  PJRT_LoadedExecutable_Fingerprint_Args fp_args{
      sizeof(PJRT_LoadedExecutable_Fingerprint_Args), nullptr, handle_, nullptr,
      0};
  pjrt_ignore_error(GetPjrtApi()->pjrt_loaded_executable_fingerprint(&fp_args));
  const char *src = fp_args.executable_fingerprint;
  size_t len = fp_args.executable_fingerprint_size;
  size_t copy_len = buf_len < len ? buf_len : len;
  for (size_t i = 0; i < copy_len; ++i) {
    out_buf[i] = src[i];
  }
  return len;
}

float LoadedExecutable::flops() const noexcept {
  PJRT_LoadedExecutable_GetExecutable_Args get_ex_args{
      sizeof(PJRT_LoadedExecutable_GetExecutable_Args), nullptr, handle_,
      nullptr};
  pjrt_ignore_error(
      GetPjrtApi()->pjrt_loaded_executable_get_executable(&get_ex_args));
  Executable exec_guard(get_ex_args.executable);
  PJRT_Executable_GetCostAnalysis_Args cost_args{
      sizeof(PJRT_Executable_GetCostAnalysis_Args), nullptr, exec_guard.raw(),
      nullptr, 0};
  pjrt_ignore_error(
      GetPjrtApi()->pjrt_executable_get_cost_analysis(&cost_args));
  return find_named_float_property(
      static_cast<const PJRT_NamedValue *>(cost_args.properties),
      cost_args.num_properties, "flops");
}

size_t LoadedExecutable::num_outputs() const noexcept {
  PJRT_LoadedExecutable_GetExecutable_Args get_ex_args{
      sizeof(PJRT_LoadedExecutable_GetExecutable_Args), nullptr, handle_,
      nullptr};
  pjrt_ignore_error(
      GetPjrtApi()->pjrt_loaded_executable_get_executable(&get_ex_args));
  Executable exec_guard(get_ex_args.executable);
  PJRT_Executable_NumOutputs_Args num_args{
      sizeof(PJRT_Executable_NumOutputs_Args), nullptr, exec_guard.raw(), 0};
  pjrt_ignore_error(GetPjrtApi()->pjrt_executable_num_outputs(&num_args));
  return num_args.num_outputs;
}

Status LoadedExecutable::optimized_program(uint8_t *out_bytes, size_t max_len,
                                           size_t *out_len) const noexcept {
  PJRT_LoadedExecutable_GetExecutable_Args get_ex_args{
      sizeof(PJRT_LoadedExecutable_GetExecutable_Args), nullptr, handle_,
      nullptr};
  pjrt_ignore_error(
      GetPjrtApi()->pjrt_loaded_executable_get_executable(&get_ex_args));
  Executable exec_guard(get_ex_args.executable);
  PJRT_Program prog{sizeof(PJRT_Program), nullptr, nullptr, 0, nullptr, 0};
  PJRT_Executable_OptimizedProgram_Args opt_args{
      sizeof(PJRT_Executable_OptimizedProgram_Args), nullptr, exec_guard.raw(),
      &prog};
  pjrt_ignore_error(GetPjrtApi()->pjrt_executable_optimized_program(&opt_args));
  *out_len = prog.code_size;
  prog.code = reinterpret_cast<const char *>(out_bytes);
  prog.code_size = max_len;
  return pjrt_error_to_status(
      GetPjrtApi()->pjrt_executable_optimized_program(&opt_args));
}

const PJRT_LoadedExecutable *LoadedExecutable::raw() const noexcept {
  return handle_;
}

Event::Event(PJRT_Event *handle) noexcept : handle_(handle) {}

Event::~Event() noexcept {
  PJRT_Event_Destroy_Args args{sizeof(PJRT_Event_Destroy_Args), nullptr,
                               handle_};
  pjrt_ignore_error(GetPjrtApi()->pjrt_event_destroy(&args));
}

Event::Event(Event &&other) noexcept : handle_(other.handle_) {
  other.handle_ = nullptr;
}

Event &Event::operator=(Event &&other) noexcept {
  PJRT_Event *next = other.handle_;
  other.handle_ = nullptr;
  PJRT_Event_Destroy_Args args{sizeof(PJRT_Event_Destroy_Args), nullptr,
                               handle_};
  pjrt_ignore_error(GetPjrtApi()->pjrt_event_destroy(&args));
  handle_ = next;
  return *this;
}

Status Event::create(Event *event_out) noexcept {
  PJRT_Event_Create_Args args{sizeof(PJRT_Event_Create_Args), nullptr, nullptr};
  PJRT_Error *err = GetPjrtApi()->pjrt_event_create(&args);
  *event_out = Event(args.event);
  return pjrt_error_to_status(err);
}

bool Event::is_ready() const noexcept {
  PJRT_Event_IsReady_Args args{sizeof(PJRT_Event_IsReady_Args),
                               nullptr,
                               handle_,
                               false,
                               {0, 0, 0, 0, 0, 0, 0}};
  pjrt_ignore_error(GetPjrtApi()->pjrt_event_is_ready(&args));
  return args.is_ready;
}

Status Event::set(int32_t error_code, const char *message) noexcept {
  const size_t msg_len =
      message != nullptr ? std::char_traits<char>::length(message) : 0U;
  PJRT_Event_Set_Args args{sizeof(PJRT_Event_Set_Args),
                           nullptr,
                           handle_,
                           error_code,
                           0,
                           message,
                           msg_len};
  return pjrt_error_to_status(GetPjrtApi()->pjrt_event_set(&args));
}

Status Event::on_ready(PJRT_Event_OnReadyCallback callback,
                       void *user_arg) noexcept {
  PJRT_Event_OnReady_Args args{sizeof(PJRT_Event_OnReady_Args), nullptr,
                               handle_, callback, user_arg};
  return pjrt_error_to_status(GetPjrtApi()->pjrt_event_on_ready(&args));
}

Status Event::await() const noexcept {
  PJRT_Event_Await_Args args{sizeof(PJRT_Event_Await_Args), nullptr, handle_};
  return pjrt_error_to_status(GetPjrtApi()->pjrt_event_await(&args));
}

Client::Client(PJRT_Client *handle) noexcept : handle_(handle) {}

Client::~Client() noexcept {
  if (handle_ != nullptr) {
    PJRT_Client_Destroy_Args args{sizeof(PJRT_Client_Destroy_Args), nullptr,
                                  handle_};
    pjrt_ignore_error(GetPjrtApi()->pjrt_client_destroy(&args));
  }
}

Client::Client(Client &&other) noexcept : handle_(other.handle_) {
  other.handle_ = nullptr;
}

Client &Client::operator=(Client &&other) noexcept {
  PJRT_Client *next = other.handle_;
  other.handle_ = nullptr;
  if (handle_ != nullptr) {
    PJRT_Client_Destroy_Args args{sizeof(PJRT_Client_Destroy_Args), nullptr,
                                  handle_};
    pjrt_ignore_error(GetPjrtApi()->pjrt_client_destroy(&args));
  }
  handle_ = next;
  return *this;
}

Status Client::create(Client *client_out) noexcept {
  PJRT_Client_Create_Args args{sizeof(PJRT_Client_Create_Args),
                               nullptr,
                               nullptr,
                               0,
                               nullptr,
                               nullptr,
                               nullptr,
                               nullptr,
                               nullptr,
                               nullptr,
                               nullptr};
  PJRT_Error *err = GetPjrtApi()->pjrt_client_create(&args);
  *client_out = Client(args.client);
  return pjrt_error_to_status(err);
}

int32_t Client::device_count() const noexcept {
  if (handle_ == nullptr) {
    return -1;
  }
  PJRT_Client_Devices_Args args{sizeof(PJRT_Client_Devices_Args), nullptr,
                                handle_, nullptr, 0};
  pjrt_ignore_error(GetPjrtApi()->pjrt_client_addressable_devices(&args));
  return static_cast<int32_t>(args.num_devices);
}

size_t Client::device_attribute_count(uint32_t device_id) const noexcept {
  PJRT_Client_LookupDevice_Args look_args{
      sizeof(PJRT_Client_LookupDevice_Args), nullptr, handle_,
      static_cast<int32_t>(device_id),       0,       nullptr};
  PJRT_Error *err = GetPjrtApi()->pjrt_client_lookup_device(&look_args);
  if (err != nullptr) {
    pjrt_ignore_error(err);
    return 0;
  }
  PJRT_Device_GetAttributes_Args attr_args{
      sizeof(PJRT_Device_GetAttributes_Args),
      nullptr,
      look_args.device,
      nullptr,
      0,
      0,
      0};
  pjrt_ignore_error(GetPjrtApi()->pjrt_device_get_attributes(&attr_args));
  return attr_args.num_attributes;
}

Status Client::buffer_from_host(uint32_t device_id, DataType dtype,
                                const int64_t *dims, size_t num_dims,
                                const uint8_t *host_data, size_t host_data_len,
                                Buffer *buffer_out) noexcept {
  (void)host_data_len;
  PJRT_Client_LookupDevice_Args look_args{
      sizeof(PJRT_Client_LookupDevice_Args), nullptr, handle_,
      static_cast<int32_t>(device_id),       0,       nullptr};
  PJRT_Error *err = GetPjrtApi()->pjrt_client_lookup_device(&look_args);
  if (err == nullptr) {
    PJRT_Client_BufferFromHostBuffer_Args h2d_args{
        sizeof(PJRT_Client_BufferFromHostBuffer_Args),
        nullptr,
        handle_,
        host_data,
        static_cast<int32_t>(dtype),
        0,
        dims,
        num_dims,
        nullptr,
        0,
        0,
        0,
        look_args.device,
        nullptr,
        nullptr,
        nullptr,
        nullptr};
    err = GetPjrtApi()->pjrt_client_buffer_from_host_buffer(&h2d_args);
    Event host_ev_guard(h2d_args.done_with_host_buffer);
    *buffer_out = Buffer(h2d_args.buffer);
  }
  return pjrt_error_to_status(err);
}

Status Client::buffer_from_host(uint32_t device_id, DataType dtype,
                                std::span<const int64_t> dims,
                                std::span<const uint8_t> host_data,
                                Buffer *buffer_out) noexcept {
  return buffer_from_host(device_id, dtype, dims.data(), dims.size(),
                          host_data.data(), host_data.size(), buffer_out);
}

Status Client::load_buffer_p2p(uint32_t device_id, DataType dtype,
                               std::span<const int64_t> dims,
                               const char *file_path,
                               uint64_t file_offset_bytes, bool strict_p2p,
                               Buffer *buffer_out) noexcept {
  PJRT_Buffer *raw_buf = nullptr;
  LibTpuCStatus st = libtpu_rs_load_tensor_from_file_p2p(
      handle_, device_id, static_cast<int32_t>(dtype), dims.data(), dims.size(),
      file_path, file_offset_bytes, strict_p2p, &raw_buf);
  *buffer_out = Buffer(raw_buf);
  return Status(st, "");
}

Result<std::vector<Buffer>>
Client::load_safetensors_p2p(const char *file_path, const char *tensor_name,
                             std::span<const uint32_t> device_ids,
                             CheckpointShardPlacement placement,
                             bool strict_p2p) noexcept {
  std::vector<PJRT_Buffer *> raw_bufs(device_ids.size(), nullptr);
  LibTpuSafetensorsP2pLoadArgs args{sizeof(LibTpuSafetensorsP2pLoadArgs),
                                    handle_,
                                    file_path,
                                    tensor_name,
                                    device_ids.data(),
                                    device_ids.size(),
                                    static_cast<uint8_t>(placement),
                                    strict_p2p,
                                    {0, 0, 0, 0, 0, 0},
                                    raw_bufs.data()};
  LibTpuCStatus st = libtpu_rs_load_safetensors_sharded_p2p(&args);
  if (st.code != 0) {
    return Result<std::vector<Buffer>>(Status(st, ""));
  }
  std::vector<Buffer> out;
  out.reserve(raw_bufs.size());
  for (PJRT_Buffer *ptr : raw_bufs) {
    out.emplace_back(ptr);
  }
  return Result<std::vector<Buffer>>(static_cast<std::vector<Buffer> &&>(out));
}

Result<std::vector<Buffer>>
Client::load_orbax_p2p(const char *manifest_path, const char *array_key,
                       std::span<const uint32_t> device_ids,
                       CheckpointShardPlacement placement,
                       bool strict_p2p) noexcept {
  std::vector<PJRT_Buffer *> raw_bufs(device_ids.size(), nullptr);
  LibTpuOrbaxP2pLoadArgs args{sizeof(LibTpuOrbaxP2pLoadArgs),
                              handle_,
                              manifest_path,
                              array_key,
                              device_ids.data(),
                              device_ids.size(),
                              static_cast<uint8_t>(placement),
                              strict_p2p,
                              {0, 0, 0, 0, 0, 0},
                              raw_bufs.data()};
  LibTpuCStatus st = libtpu_rs_load_orbax_ocdbt_sharded_p2p(&args);
  if (st.code != 0) {
    return Result<std::vector<Buffer>>(Status(st, ""));
  }
  std::vector<Buffer> out;
  out.reserve(raw_bufs.size());
  for (PJRT_Buffer *ptr : raw_bufs) {
    out.emplace_back(ptr);
  }
  return Result<std::vector<Buffer>>(static_cast<std::vector<Buffer> &&>(out));
}

Status Client::compile(const char *format, const uint8_t *code, size_t code_len,
                       LoadedExecutable *exec_out) noexcept {
  size_t fmt_len = 0;
  while (format[fmt_len] != '\0') {
    ++fmt_len;
  }
  return compile(
      std::string_view(format, fmt_len),
      std::string_view(reinterpret_cast<const char *>(code), code_len),
      exec_out);
}

Status Client::compile(std::string_view format, std::string_view code,
                       LoadedExecutable *exec_out) noexcept {
  PJRT_Program prog{sizeof(PJRT_Program), nullptr,       code.data(),
                    code.size(),          format.data(), format.size()};
  PJRT_Client_Compile_Args comp_args{sizeof(PJRT_Client_Compile_Args),
                                     nullptr,
                                     handle_,
                                     &prog,
                                     nullptr,
                                     0,
                                     nullptr};
  PJRT_Error *err = GetPjrtApi()->pjrt_client_compile(&comp_args);
  if (err == nullptr) {
    *exec_out = LoadedExecutable(comp_args.executable);
  }
  return pjrt_error_to_status(err);
}

Status Client::deserialize_executable(const uint8_t *bytes, size_t bytes_len,
                                      LoadedExecutable *exec_out) noexcept {
  PJRT_Executable_DeserializeAndLoad_Args deser_args{
      sizeof(PJRT_Executable_DeserializeAndLoad_Args),
      nullptr,
      handle_,
      reinterpret_cast<const char *>(bytes),
      bytes_len,
      nullptr,
      nullptr,
      0};
  PJRT_Error *err =
      GetPjrtApi()->pjrt_executable_deserialize_and_load(&deser_args);
  if (err == nullptr) {
    *exec_out = LoadedExecutable(deser_args.loaded_executable);
  }
  return pjrt_error_to_status(err);
}

Status Client::compile_and_execute_nd(uint32_t device_id, const char *format,
                                      const uint8_t *code, size_t code_len,
                                      DataType dtype, const int64_t *dims,
                                      size_t num_dims, const uint8_t *in0_data,
                                      const uint8_t *in1_data, size_t byte_len,
                                      uint8_t *out_data) noexcept {
  LibTpuCStatus st = libtpu_rs_compile_and_execute_nd(
      handle_, device_id, format, code, code_len, static_cast<int32_t>(dtype),
      dims, num_dims, in0_data, in1_data, byte_len, out_data);
  return Status(st, "");
}

ExecutionBackend Client::execution_backend() const noexcept {
  if (handle_ == nullptr) {
    return ExecutionBackend::Unknown;
  }
  uint8_t raw_prov = 2U;
  LibTpuCStatus st = libtpu_rs_query_execution_backend(handle_, &raw_prov);
  libtpu_rs_status_free(st);
  return static_cast<ExecutionBackend>(raw_prov);
}

PciAttachment Client::pci_attachment() const noexcept {
  if (handle_ == nullptr) {
    return PciAttachment::OfflineUnattached;
  }
  uint8_t raw_att = 0U;
  LibTpuCStatus st = libtpu_rs_query_pci_attachment(handle_, &raw_att);
  libtpu_rs_status_free(st);
  return static_cast<PciAttachment>(raw_att);
}

ComputeProvenance
Client::compute_provenance(uint32_t device_id) const noexcept {
  if (handle_ == nullptr) {
    return ComputeProvenance::HostCpuSimdRuntime;
  }
  uint8_t raw_prov = 0U;
  LibTpuCStatus st =
      libtpu_rs_query_compute_provenance(handle_, device_id, &raw_prov);
  libtpu_rs_status_free(st);
  return static_cast<ComputeProvenance>(raw_prov);
}

Result<HostSimdCapabilities> Client::host_simd_capabilities() const noexcept {
  if (handle_ == nullptr) {
    return Result<HostSimdCapabilities>(
        Status(LibTpuCStatus{3, nullptr}, "Client is null"));
  }
  HostSimdCapabilities caps{};
  (void)libtpu_rs_query_host_simd_capabilities(&caps);
  return Result<HostSimdCapabilities>(caps);
}

PJRT_Client *Client::raw() const noexcept { return handle_; }

Profiler::Profiler() noexcept : handle_(nullptr), status_(TpuStatus_New()) {
  TpuProfiler_Create(&handle_, status_);
}

Profiler::~Profiler() noexcept {
  TpuProfiler_Destroy(handle_);
  TpuStatus_Free(status_);
}

Profiler::Profiler(Profiler &&other) noexcept
    : handle_(other.handle_), status_(other.status_) {
  other.handle_ = nullptr;
  other.status_ = nullptr;
}

Profiler &Profiler::operator=(Profiler &&other) noexcept {
  TpuProfiler *next_handle = other.handle_;
  TpuStatus *next_status = other.status_;
  other.handle_ = nullptr;
  other.status_ = nullptr;
  TpuProfiler_Destroy(handle_);
  TpuStatus_Free(status_);
  handle_ = next_handle;
  status_ = next_status;
  return *this;
}

bool Profiler::start() noexcept {
  TpuProfiler_Start(handle_, status_);
  return TpuStatus_Ok(status_);
}

bool Profiler::stop() noexcept {
  TpuProfiler_Stop(handle_, status_);
  return TpuStatus_Ok(status_);
}

size_t Profiler::collect_size() noexcept {
  size_t sz = 0;
  TpuProfiler_CollectData(handle_, status_, nullptr, &sz);
  return sz;
}

Result<std::vector<std::byte>> Profiler::merge_multihost_xspaces(
    uint32_t pod_slice_id, uint64_t skew_budget_ns,
    std::span<const uint32_t> host_ids, std::span<const int64_t> ptp_offsets_ns,
    std::span<const std::span<const std::byte>> xspace_blobs) noexcept {
  if (host_ids.empty() || host_ids.size() != ptp_offsets_ns.size() ||
      host_ids.size() != xspace_blobs.size()) {
    return Result<std::vector<std::byte>>(Status(
        LibTpuCStatus{static_cast<int32_t>(ErrorCode::InvalidArgument),
                      nullptr},
        "merge_multihost_xspaces requires non-empty equal-length spans"));
  }
  std::vector<const uint8_t *> ptrs(xspace_blobs.size(), nullptr);
  std::vector<size_t> lens(xspace_blobs.size(), 0);
  for (size_t i = 0; i < xspace_blobs.size(); ++i) {
    ptrs[i] = reinterpret_cast<const uint8_t *>(xspace_blobs[i].data());
    lens[i] = xspace_blobs[i].size();
  }
  size_t required_len = 0;
  LibTpuMultiHostXSpaceMergeArgs query_args{
      sizeof(LibTpuMultiHostXSpaceMergeArgs),
      pod_slice_id,
      static_cast<uint32_t>(host_ids.size()),
      skew_budget_ns,
      host_ids.data(),
      ptp_offsets_ns.data(),
      ptrs.data(),
      lens.data(),
      nullptr,
      0,
      &required_len};
  LibTpuCStatus q_st = libtpu_rs_merge_multihost_xspace_pb(&query_args);
  if (q_st.code != 0) {
    return Result<std::vector<std::byte>>(Status(q_st, ""));
  }
  std::vector<std::byte> merged(required_len);
  query_args.out_bytes = reinterpret_cast<uint8_t *>(merged.data());
  query_args.max_out_len = merged.size();
  (void)libtpu_rs_merge_multihost_xspace_pb(&query_args);
  return Result<std::vector<std::byte>>(
      static_cast<std::vector<std::byte> &&>(merged));
}

Result<std::vector<std::byte>> Profiler::merge_multihost_xspace(
    uint32_t pod_slice_id, uint64_t skew_budget_ns,
    std::span<const uint32_t> host_ids, std::span<const int64_t> ptp_offsets_ns,
    std::span<const std::span<const std::byte>> xspace_blobs) noexcept {
  if (host_ids.empty() || host_ids.size() != ptp_offsets_ns.size() ||
      host_ids.size() != xspace_blobs.size()) {
    return Result<std::vector<std::byte>>(
        Status(LibTpuCStatus{static_cast<int32_t>(ErrorCode::InvalidArgument),
                             nullptr},
               "merge_multihost_xspace requires non-empty equal-length spans"));
  }
  std::vector<const uint8_t *> ptrs(xspace_blobs.size(), nullptr);
  std::vector<size_t> lens(xspace_blobs.size(), 0);
  for (size_t i = 0; i < xspace_blobs.size(); ++i) {
    ptrs[i] = reinterpret_cast<const uint8_t *>(xspace_blobs[i].data());
    lens[i] = xspace_blobs[i].size();
  }
  size_t required_len = 0;
  LibTpuMultiHostXSpaceMergeArgs query_args{
      sizeof(LibTpuMultiHostXSpaceMergeArgs),
      pod_slice_id,
      static_cast<uint32_t>(host_ids.size()),
      skew_budget_ns,
      host_ids.data(),
      ptp_offsets_ns.data(),
      ptrs.data(),
      lens.data(),
      nullptr,
      0,
      &required_len};
  LibTpuCStatus q_st = libtpu_rs_merge_multihost_xspace(&query_args);
  if (q_st.code != 0) {
    return Result<std::vector<std::byte>>(Status(q_st, ""));
  }
  std::vector<std::byte> merged(required_len);
  query_args.out_bytes = reinterpret_cast<uint8_t *>(merged.data());
  query_args.max_out_len = merged.size();
  (void)libtpu_rs_merge_multihost_xspace(&query_args);
  return Result<std::vector<std::byte>>(
      static_cast<std::vector<std::byte> &&>(merged));
}

Topology::Topology() noexcept : handle_(TpuUtil_GetTopologyPtr()) {}

int32_t Topology::logical_devices_per_host() const noexcept {
  return TpuTopology_LogicalDevicesPerHost(handle_, 0);
}

int32_t Topology::chip_bounds_x() const noexcept {
  return TpuTopology_ChipBounds_X(handle_);
}

int32_t Topology::chip_bounds_y() const noexcept {
  return TpuTopology_ChipBounds_Y(handle_);
}

int32_t Topology::chip_bounds_z() const noexcept {
  return TpuTopology_ChipBounds_Z(handle_);
}

int32_t Topology::version() const noexcept {
  return TpuTopology_Version(handle_);
}

Status Topology::process_coord_from_id(size_t process_id,
                                       int32_t coords_out[3]) const noexcept {
  PJRT_TpuTopology_MappingQuery_Args args{
      sizeof(PJRT_TpuTopology_MappingQuery_Args), nullptr, nullptr, process_id,
      reinterpret_cast<size_t>(coords_out),       0};
  return pjrt_error_to_status(PJRT_TpuTopology_ProcessCoordFromId(&args));
}

size_t Topology::chip_id_from_coord(int32_t x, int32_t y,
                                    int32_t z) const noexcept {
  const int32_t coords[3] = {x, y, z};
  PJRT_TpuTopology_MappingQuery_Args args{
      sizeof(PJRT_TpuTopology_MappingQuery_Args), nullptr, nullptr,
      reinterpret_cast<size_t>(coords),           0,       0};
  pjrt_ignore_error(PJRT_TpuTopology_ChipIdFromCoord(&args));
  return args.out_first;
}

Status
Topology::compute_subslice_for_devices(const int32_t *device_ids,
                                       size_t num_devices,
                                       int32_t origin_out[3]) const noexcept {
  const int32_t default_dims[3] = {2, 2, 1};
  return compute_subslice_for_devices(std::span<const int32_t, 3>(default_dims),
                                      device_ids, num_devices, origin_out);
}

Status Topology::compute_subslice_for_devices(
    std::span<const int32_t, 3> subslice_dims, const int32_t *device_ids,
    size_t num_devices, int32_t origin_out[3]) const noexcept {
  PJRT_TpuTopology_ComputeSubsliceForDevices_Args args{
      sizeof(PJRT_TpuTopology_ComputeSubsliceForDevices_Args),
      nullptr,
      nullptr,
      subslice_dims.data(),
      subslice_dims.size(),
      device_ids,
      num_devices,
      origin_out};
  return pjrt_error_to_status(
      PJRT_TpuTopology_ComputeSubsliceForDevices(&args));
}

SdkClient::SdkClient() noexcept : api_(GetLibtpuSdkApi()), handle_(nullptr) {
  LibtpuSdk_Client_Args args{nullptr};
  sdk_ignore_error(api_, api_->client_create(&args));
  handle_ = args.client;
}

SdkClient::~SdkClient() noexcept {
  if (handle_ != nullptr) {
    LibtpuSdk_Client_Args args{handle_};
    sdk_ignore_error(api_, api_->client_destroy(&args));
  }
}

SdkClient::SdkClient(SdkClient &&other) noexcept
    : api_(other.api_), handle_(other.handle_) {
  other.handle_ = nullptr;
}

SdkClient &SdkClient::operator=(SdkClient &&other) noexcept {
  LibtpuSdk_Client *next = other.handle_;
  other.handle_ = nullptr;
  if (handle_ != nullptr) {
    LibtpuSdk_Client_Args args{handle_};
    sdk_ignore_error(api_, api_->client_destroy(&args));
  }
  handle_ = next;
  return *this;
}

size_t SdkClient::core_state_summary_size() const noexcept {
  LibtpuSdk_GetRuntimeStatus_Args rstat_args{
      handle_, true, {0, 0, 0, 0, 0, 0, 0}, nullptr};
  sdk_ignore_error(api_, api_->get_runtime_status(&rstat_args));
  LibtpuSdk_RuntimeStatus_GetCoreStateSummary_Args sum_args{rstat_args.status,
                                                            nullptr, 0};
  sdk_ignore_error(api_,
                   api_->runtime_status_get_core_state_summary(&sum_args));
  LibtpuSdk_RuntimeStatus_Destroy_Args del_args{rstat_args.status};
  sdk_ignore_error(api_, api_->runtime_status_destroy(&del_args));
  return sum_args.summary_size;
}

size_t SdkClient::metric_value_count(const char *metric_name) const noexcept {
  LibtpuSdk_GetMetric_Args m_args{handle_, metric_name, nullptr};
  sdk_ignore_error(api_, api_->get_metric(&m_args));
  LibtpuSdk_GetMetricValues_Args v_args{m_args.metric, nullptr, 0};
  sdk_ignore_error(api_, api_->get_metric_values(&v_args));
  return v_args.num_values;
}

double SdkClient::metric_sum(const char *metric_name) const noexcept {
  LibtpuSdk_GetMetric_Args m_args{handle_, metric_name, nullptr};
  sdk_ignore_error(api_, api_->get_metric(&m_args));
  LibtpuSdk_GetMetricValues_Args v_args{m_args.metric, nullptr, 0};
  sdk_ignore_error(api_, api_->get_metric_values(&v_args));
  double total = 0.0;
  for (size_t i = 0; i < v_args.num_values; ++i) {
    total += std::strtod(v_args.values[i], nullptr);
  }
  return total;
}

size_t SdkClient::chip_count() const noexcept {
  LibtpuSdk_GetChipCoordinates_Args c_args{handle_, nullptr, 0};
  sdk_ignore_error(api_, api_->get_chip_coordinates(&c_args));
  return c_args.num_coords;
}

int64_t SdkClient::register_debug_callback(const void *callback,
                                           void *user_data) noexcept {
  LibtpuSdk_RegisterDebugCallback_Args args{handle_, callback, user_data, 0};
  sdk_ignore_error(api_, api_->register_debug_callback(&args));
  return args.callback_id;
}

bool SdkClient::unregister_debug_callback(int64_t callback_id) noexcept {
  LibtpuSdk_UnregisterDebugCallback_Args args{handle_, callback_id};
  LibtpuSdk_Error *err = api_->unregister_debug_callback(&args);
  if (err != nullptr) {
    sdk_ignore_error(api_, err);
    return false;
  }
  return true;
}

size_t SdkClient::trigger_debug_callbacks() const noexcept {
  return LibtpuSdk_TriggerDebugCallbacks(handle_);
}

PjrtApiView::PjrtApiView() noexcept : api_(GetPjrtApi()) {}

size_t PjrtApiView::struct_size() const noexcept { return api_->struct_size; }

int32_t PjrtApiView::minor_version() const noexcept {
  return api_->pjrt_api_version.minor_version;
}

size_t PjrtApiView::extension_count() const noexcept {
  size_t count = 0;
  const PJRT_Extension_Base *cur = api_->extension_start;
  while (cur != nullptr) {
    ++count;
    cur = cur->next;
  }
  return count;
}

const PJRT_Extension_Base *
PjrtApiView::find_extension(int32_t ext_type) const noexcept {
  const PJRT_Extension_Base *cur = api_->extension_start;
  while (cur != nullptr) {
    if (cur->ext_type == ext_type) {
      return cur;
    }
    cur = cur->next;
  }
  return nullptr;
}

size_t PjrtApiView::memory_description_count() const noexcept {
  PJRT_DeviceDescription_MemoryDescriptions_Args args{
      sizeof(PJRT_DeviceDescription_MemoryDescriptions_Args),
      nullptr,
      nullptr,
      nullptr,
      0,
      -1};
  pjrt_ignore_error(PJRT_MemoryDescriptions_Get(&args));
  return args.num_memory_descriptions;
}

bool PjrtApiView::default_layout_allocated() const noexcept {
  const int64_t dims[2] = {8, 128};
  PJRT_Layouts_DefaultLayout_Args args{sizeof(PJRT_Layouts_DefaultLayout_Args),
                                       nullptr,
                                       nullptr,
                                       11,
                                       0,
                                       dims,
                                       2,
                                       nullptr};
  pjrt_ignore_error(PJRT_Layouts_Topology_GetDefaultLayout(&args));
  PJRT_Layouts_MemoryLayout *layout =
      static_cast<PJRT_Layouts_MemoryLayout *>(args.layout_out);
  PJRT_Layouts_Destroy_Args del_args{sizeof(PJRT_Layouts_Destroy_Args), nullptr,
                                     layout};
  pjrt_ignore_error(PJRT_Layouts_MemoryLayout_Destroy(&del_args));
  return layout != nullptr;
}

size_t PjrtApiView::create_raw_buffer_device_ptr(Buffer &buf) const noexcept {
  RawBuffer raw_buf;
  (void)RawBuffer::create_from_buffer(buf, &raw_buf);
  return reinterpret_cast<size_t>(raw_buf.host_pointer());
}

size_t PjrtApiView::cross_host_send(size_t transfer_tag) const noexcept {
  Client xh_client;
  (void)Client::create(&xh_client);
  const float payload[1] = {42.0F};
  const int64_t dims[1] = {1};
  Buffer send_buf;
  Buffer recv_buf;
  (void)xh_client.buffer_from_host(0U, DataType::F32, dims, 1U,
                                   reinterpret_cast<const uint8_t *>(payload),
                                   sizeof(payload), &send_buf);
  (void)xh_client.buffer_from_host(0U, DataType::F32, dims, 1U,
                                   reinterpret_cast<const uint8_t *>(payload),
                                   sizeof(payload), &recv_buf);
  PJRT_Buffer *send_arr[1] = {send_buf.raw_mut()};
  PJRT_Buffer *recv_arr[1] = {recv_buf.raw_mut()};
  PJRT_CrossHostTransfers_Args send_args{sizeof(PJRT_CrossHostTransfers_Args),
                                         nullptr,
                                         xh_client.raw(),
                                         send_arr,
                                         1U,
                                         transfer_tag,
                                         nullptr};
  pjrt_ignore_error(PJRT_CrossHostTransfers_SendBuffers(&send_args));
  PJRT_CrossHostTransfers_Args recv_args{sizeof(PJRT_CrossHostTransfers_Args),
                                         nullptr,
                                         xh_client.raw(),
                                         recv_arr,
                                         1U,
                                         transfer_tag,
                                         nullptr};
  pjrt_ignore_error(PJRT_CrossHostTransfers_ReceiveBuffers(&recv_args));
  const size_t ev_addr = reinterpret_cast<size_t>(send_args.out_event);
  Event send_ev(send_args.out_event);
  Event recv_ev(recv_args.out_event);
  return ev_addr;
}

size_t PjrtApiView::runtime_abi_version_proto_size() const noexcept {
  PJRT_TpuExecutable_ProtoQuery_Args args{
      sizeof(PJRT_TpuExecutable_ProtoQuery_Args),
      nullptr,
      nullptr,
      0,
      0,
      nullptr};
  pjrt_ignore_error(PJRT_AbiVersion_RuntimeToProto(&args));
  PJRT_Metadata_Destroy_Args del_args{sizeof(PJRT_Metadata_Destroy_Args),
                                      nullptr, args.holder};
  pjrt_ignore_error(PJRT_ExecutableMetadata_Destroy(&del_args));
  return args.serialized_bytes_size;
}

size_t PjrtApiView::executable_abi_version_proto_size() const noexcept {
  PJRT_TpuExecutable_ProtoQuery_Args args{
      sizeof(PJRT_TpuExecutable_ProtoQuery_Args),
      nullptr,
      nullptr,
      0,
      0,
      nullptr};
  pjrt_ignore_error(PJRT_AbiVersion_ExecutableToProto(&args));
  PJRT_Metadata_Destroy_Args del_args{sizeof(PJRT_Metadata_Destroy_Args),
                                      nullptr, args.holder};
  pjrt_ignore_error(PJRT_ExecutableMetadata_Destroy(&del_args));
  return args.serialized_bytes_size;
}

size_t PjrtApiView::abi_platform_id() const noexcept {
  PJRT_Metadata_Get_Args args{sizeof(PJRT_Metadata_Get_Args), nullptr, nullptr,
                              0};
  pjrt_ignore_error(PJRT_AbiVersion_RuntimePlatformId(&args));
  return args.metadata_out;
}

bool PjrtApiView::executable_metadata_allocated() const noexcept {
  PJRT_Metadata_Get_Args args{sizeof(PJRT_Metadata_Get_Args), nullptr, nullptr,
                              0};
  pjrt_ignore_error(PJRT_ExecutableMetadata_Get(&args));
  void *holder = reinterpret_cast<void *>(args.metadata_out);
  PJRT_Metadata_Destroy_Args del_args{sizeof(PJRT_Metadata_Destroy_Args),
                                      nullptr, holder};
  pjrt_ignore_error(PJRT_ExecutableMetadata_Destroy(&del_args));
  return holder != nullptr;
}

bool PjrtApiView::allocate_host_memory(size_t size) const noexcept {
  PJRT_HostMemoryAllocator_Allocate_Args args{
      sizeof(PJRT_HostMemoryAllocator_Allocate_Args),
      nullptr,
      nullptr,
      size,
      0,
      0,
      nullptr,
      nullptr,
      nullptr};
  pjrt_ignore_error(PJRT_HostMemoryAllocator_Allocate(&args));
  void *allocated_ptr = args.ptr;
  pjrt_host_memory_deleter(args.deleter_arg);
  return allocated_ptr != nullptr;
}

Device::Device(PJRT_Device *handle) noexcept : handle_(handle) {}

PJRT_Device *Device::raw() const noexcept { return handle_; }

Memory::Memory(PJRT_Memory *handle) noexcept : handle_(handle) {}

PJRT_Memory *Memory::raw() const noexcept { return handle_; }

Executable::Executable(PJRT_Executable *handle) noexcept : handle_(handle) {}

Executable::~Executable() noexcept {
  PJRT_Executable_Destroy_Args args{sizeof(PJRT_Executable_Destroy_Args),
                                    nullptr, handle_};
  pjrt_ignore_error(GetPjrtApi()->pjrt_executable_destroy(&args));
}

Executable::Executable(Executable &&other) noexcept : handle_(other.handle_) {
  other.handle_ = nullptr;
}

Executable &Executable::operator=(Executable &&other) noexcept {
  PJRT_Executable *next = other.handle_;
  other.handle_ = nullptr;
  PJRT_Executable_Destroy_Args args{sizeof(PJRT_Executable_Destroy_Args),
                                    nullptr, handle_};
  pjrt_ignore_error(GetPjrtApi()->pjrt_executable_destroy(&args));
  handle_ = next;
  return *this;
}

PJRT_Executable *Executable::raw() const noexcept { return handle_; }

PhaseCompiler::PhaseCompiler() noexcept : handle_(0) {
  PJRT_PhaseCompile_GetCompiler_Args args{
      sizeof(PJRT_PhaseCompile_GetCompiler_Args), nullptr, nullptr, 0};
  pjrt_ignore_error(PJRT_PhaseCompile_GetCompiler(&args));
  handle_ = args.compiler_out;
}

PhaseCompiler::~PhaseCompiler() noexcept {
  PJRT_PhaseCompile_Destroy_Args args{sizeof(PJRT_PhaseCompile_Destroy_Args),
                                      nullptr,
                                      reinterpret_cast<void *>(handle_)};
  pjrt_ignore_error(PJRT_PhaseCompile_DestroyCompiler(&args));
}

PhaseCompiler::PhaseCompiler(PhaseCompiler &&other) noexcept
    : handle_(other.handle_) {
  other.handle_ = 0;
}

PhaseCompiler &PhaseCompiler::operator=(PhaseCompiler &&other) noexcept {
  size_t next = other.handle_;
  other.handle_ = 0;
  PJRT_PhaseCompile_Destroy_Args args{sizeof(PJRT_PhaseCompile_Destroy_Args),
                                      nullptr,
                                      reinterpret_cast<void *>(handle_)};
  pjrt_ignore_error(PJRT_PhaseCompile_DestroyCompiler(&args));
  handle_ = next;
  return *this;
}

size_t PhaseCompiler::phase_count() const noexcept {
  PJRT_PhaseCompile_GetPhaseNames_Args args{
      sizeof(PJRT_PhaseCompile_GetPhaseNames_Args),
      nullptr,
      reinterpret_cast<const void *>(handle_),
      nullptr,
      nullptr,
      0};
  pjrt_ignore_error(PJRT_PhaseCompile_GetPhaseNames(&args));
  return args.num_phase_names;
}

size_t PhaseCompiler::run_phase(const char *phase_name, const char *input_bytes,
                                size_t input_size) noexcept {
  PJRT_PhaseCompile_RunPhase_Args args{sizeof(PJRT_PhaseCompile_RunPhase_Args),
                                       nullptr,
                                       reinterpret_cast<void *>(handle_),
                                       input_bytes,
                                       input_size,
                                       phase_name,
                                       0};
  pjrt_ignore_error(PJRT_PhaseCompile_RunPhase(&args));
  return args.output_status;
}

MegascaleContext::MegascaleContext() noexcept : handle_(0) {
  PJRT_Megascale_Query_Args args{sizeof(PJRT_Megascale_Query_Args), nullptr, 0,
                                 0};
  pjrt_ignore_error(PJRT_Megascale_CreateClientContext(&args));
  handle_ = args.out_value;
}

MegascaleContext::~MegascaleContext() noexcept {
  PJRT_Megascale_Handle_Args args{sizeof(PJRT_Megascale_Handle_Args), nullptr,
                                  reinterpret_cast<void *>(handle_)};
  pjrt_ignore_error(PJRT_Megascale_DeleteClientContext(&args));
}

MegascaleContext::MegascaleContext(MegascaleContext &&other) noexcept
    : handle_(other.handle_) {
  other.handle_ = 0;
}

MegascaleContext &
MegascaleContext::operator=(MegascaleContext &&other) noexcept {
  size_t next = other.handle_;
  other.handle_ = 0;
  PJRT_Megascale_Handle_Args args{sizeof(PJRT_Megascale_Handle_Args), nullptr,
                                  reinterpret_cast<void *>(handle_)};
  pjrt_ignore_error(PJRT_Megascale_DeleteClientContext(&args));
  handle_ = next;
  return *this;
}

size_t MegascaleContext::barrier() noexcept {
  PJRT_Megascale_Query_Args args{sizeof(PJRT_Megascale_Query_Args), nullptr,
                                 handle_, 0};
  pjrt_ignore_error(PJRT_Megascale_Barrier(&args));
  return args.out_value;
}

size_t MegascaleContext::num_slices() const noexcept {
  PJRT_Megascale_Query_Args args{sizeof(PJRT_Megascale_Query_Args), nullptr,
                                 handle_, 0};
  pjrt_ignore_error(PJRT_Megascale_GetNumSlices(&args));
  return args.out_value;
}

EmbeddingEngine::EmbeddingEngine() noexcept
    : state_(TpuEmbeddingEngineState_Create()) {}

EmbeddingEngine::~EmbeddingEngine() noexcept {
  TpuEmbeddingEngineState_Free(state_);
}

const void *EmbeddingEngine::raw_state() const noexcept {
  return TpuEmbeddingEngineState_GetState(state_);
}

const TpuEmbeddingEngineState *EmbeddingEngine::state_handle() const noexcept {
  return state_;
}

std::string EmbeddingEngine::partition_parameters(const char *config_bytes,
                                                  size_t config_size) noexcept {
  size_t out_sz = 0;
  char *out_ptr = nullptr;
  TpuEmbeddingEngine_Params params{sizeof(TpuEmbeddingEngine_Params),
                                   nullptr,
                                   config_bytes,
                                   config_size,
                                   &out_sz,
                                   &out_ptr,
                                   nullptr};
  (void)TpuEmbeddingEngine_ExecutePartitioner(&params);
  std::string result = make_safe_string(out_ptr, out_sz);
  TpuConfigurationApi_FreeCharArray(out_ptr);
  return result;
}

size_t EmbeddingEngine::write_parameters(const char *table_name,
                                         size_t table_name_len,
                                         const float *values,
                                         size_t count) noexcept {
  size_t written = 0;
  TpuEmbeddingEngine_WriteParameters_Params params{
      sizeof(TpuEmbeddingEngine_WriteParameters_Params),
      nullptr,
      table_name,
      table_name_len,
      values,
      nullptr,
      count,
      &written,
      nullptr};
  (void)TpuEmbeddingEngine_WriteParameters(&params);
  return written;
}

size_t EmbeddingEngine::read_parameters(const char *table_name,
                                        size_t table_name_len,
                                        float *out_values,
                                        size_t count) noexcept {
  size_t read_count = 0;
  TpuEmbeddingEngine_WriteParameters_Params params{
      sizeof(TpuEmbeddingEngine_WriteParameters_Params),
      nullptr,
      table_name,
      table_name_len,
      nullptr,
      out_values,
      count,
      &read_count,
      nullptr};
  (void)TpuEmbeddingEngine_ReadParameters(&params);
  return read_count;
}

size_t EmbeddingEngine::build_load_optimizer_hlo() noexcept {
  TpuSerializedProto proto_out{nullptr, 0};
  TpuEmbeddingEngine_Computation_Params params{
      sizeof(TpuEmbeddingEngine_Computation_Params),
      nullptr,
      "table_0",
      7,
      nullptr,
      0,
      nullptr,
      0,
      nullptr,
      0,
      &proto_out,
      nullptr};
  (void)TpuEmbeddingEngine_RecvActivationsComputation(&params);
  size_t sz = proto_out.size;
  TpuConfigurationApi_FreeCharArray(proto_out.bytes);
  return sz;
}

Communicator::Communicator() noexcept
    : Communicator(std::span<const int32_t>()) {}

Communicator::Communicator(std::span<const int32_t> device_ids) noexcept
    : handle_(nullptr) {
  PJRT_Collectives_CreateCommunicator_Args args{
      sizeof(PJRT_Collectives_CreateCommunicator_Args),
      nullptr,
      nullptr,
      device_ids.data(),
      device_ids.size(),
      nullptr};
  pjrt_ignore_error(PJRT_Collectives_CreateCommunicator(&args));
  handle_ = static_cast<PJRT_Collectives_Communicator *>(args.communicator);
}

Communicator::~Communicator() noexcept {
  PJRT_Communicator_Destroy_Args args{sizeof(PJRT_Communicator_Destroy_Args),
                                      nullptr, handle_};
  pjrt_ignore_error(PJRT_Communicator_Destroy(&args));
}

Communicator::Communicator(Communicator &&other) noexcept
    : handle_(other.handle_) {
  other.handle_ = nullptr;
}

Communicator &Communicator::operator=(Communicator &&other) noexcept {
  PJRT_Collectives_Communicator *next = other.handle_;
  other.handle_ = nullptr;
  PJRT_Communicator_Destroy_Args args{sizeof(PJRT_Communicator_Destroy_Args),
                                      nullptr, handle_};
  pjrt_ignore_error(PJRT_Communicator_Destroy(&args));
  handle_ = next;
  return *this;
}

Status Communicator::all_reduce(Buffer &send_buf, Buffer *recv_buf,
                                size_t count) noexcept {
  PJRT_Communicator_AllReduce_Args args{
      sizeof(PJRT_Communicator_AllReduce_Args),
      nullptr,
      handle_,
      send_buf.raw_mut(),
      recv_buf->raw_mut(),
      0,
      0,
      count,
      nullptr};
  Status st = pjrt_error_to_status(PJRT_Communicator_AllReduce(&args));
  Event ev_guard(static_cast<PJRT_Event *>(args.event));
  return st;
}

Status Communicator::reduce_scatter(Buffer &send_buf, Buffer *recv_buf,
                                    size_t count) noexcept {
  PJRT_Communicator_AllReduce_Args args{
      sizeof(PJRT_Communicator_AllReduce_Args),
      nullptr,
      handle_,
      send_buf.raw_mut(),
      recv_buf->raw_mut(),
      0,
      0,
      count,
      nullptr};
  Status st = pjrt_error_to_status(PJRT_Communicator_ReduceScatter(&args));
  Event ev_guard(static_cast<PJRT_Event *>(args.event));
  return st;
}

Status Communicator::all_gather(Buffer &send_buf, Buffer *recv_buf,
                                size_t count) noexcept {
  PJRT_Communicator_AllGather_Args args{
      sizeof(PJRT_Communicator_AllGather_Args),
      nullptr,
      handle_,
      send_buf.raw_mut(),
      recv_buf->raw_mut(),
      count,
      nullptr};
  Status st = pjrt_error_to_status(PJRT_Communicator_AllGather(&args));
  Event ev_guard(static_cast<PJRT_Event *>(args.event));
  return st;
}

Status Communicator::all_to_all(Buffer &send_buf, Buffer *recv_buf,
                                size_t count) noexcept {
  PJRT_Communicator_CollectivePermute_Args args{
      sizeof(PJRT_Communicator_CollectivePermute_Args),
      nullptr,
      handle_,
      send_buf.raw_mut(),
      recv_buf->raw_mut(),
      nullptr,
      count,
      nullptr};
  Status st = pjrt_error_to_status(PJRT_Communicator_AllToAll(&args));
  Event ev_guard(static_cast<PJRT_Event *>(args.event));
  return st;
}

Status Communicator::collective_permute(Buffer &send_buf, Buffer *recv_buf,
                                        size_t count) noexcept {
  return collective_permute(send_buf, recv_buf, count,
                            std::span<const int32_t>());
}

Status Communicator::collective_permute(
    Buffer &send_buf, Buffer *recv_buf, size_t count,
    std::span<const int32_t> source_target_pairs) noexcept {
  PJRT_Communicator_CollectivePermute_Args args{
      sizeof(PJRT_Communicator_CollectivePermute_Args),
      nullptr,
      handle_,
      send_buf.raw_mut(),
      recv_buf->raw_mut(),
      source_target_pairs.empty() ? nullptr : source_target_pairs.data(),
      source_target_pairs.empty() ? 0U : source_target_pairs.size(),
      nullptr};
  (void)count;
  Status st = pjrt_error_to_status(PJRT_Communicator_CollectivePermute(&args));
  Event ev_guard(static_cast<PJRT_Event *>(args.event));
  return st;
}

std::string Communicator::to_string() const noexcept {
  PJRT_Communicator_ToString_Args args{sizeof(PJRT_Communicator_ToString_Args),
                                       nullptr, handle_, 0, 0};
  pjrt_ignore_error(PJRT_Communicator_ToString(&args));
  return make_safe_string(reinterpret_cast<const char *>(args.str_out),
                          args.str_size);
}

AsyncTransferManager::AsyncTransferManager(const Client &client) noexcept
    : handle_(nullptr) {
  PJRT_Client_CreateBuffersForAsyncHostToDevice_Args args{
      sizeof(PJRT_Client_CreateBuffersForAsyncHostToDevice_Args),
      nullptr,
      client.raw(),
      nullptr,
      1,
      nullptr,
      0,
      nullptr,
      nullptr};
  pjrt_ignore_error(
      GetPjrtApi()->pjrt_client_create_buffers_for_async_host_to_device(&args));
  handle_ = args.transfer_manager;
}

AsyncTransferManager::~AsyncTransferManager() noexcept {
  PJRT_AsyncHostToDeviceTransferManager_Destroy_Args args{
      sizeof(PJRT_AsyncHostToDeviceTransferManager_Destroy_Args), nullptr,
      handle_};
  pjrt_ignore_error(GetPjrtApi()->pjrt_async_transfer_manager_destroy(&args));
}

AsyncTransferManager::AsyncTransferManager(
    AsyncTransferManager &&other) noexcept
    : handle_(other.handle_) {
  other.handle_ = nullptr;
}

AsyncTransferManager &
AsyncTransferManager::operator=(AsyncTransferManager &&other) noexcept {
  PJRT_AsyncHostToDeviceTransferManager *next = other.handle_;
  other.handle_ = nullptr;
  PJRT_AsyncHostToDeviceTransferManager_Destroy_Args args{
      sizeof(PJRT_AsyncHostToDeviceTransferManager_Destroy_Args), nullptr,
      handle_};
  pjrt_ignore_error(GetPjrtApi()->pjrt_async_transfer_manager_destroy(&args));
  handle_ = next;
  return *this;
}

Status AsyncTransferManager::transfer_data(int32_t buffer_index,
                                           const void *data, int64_t offset,
                                           int64_t transfer_size,
                                           bool is_last_transfer) noexcept {
  PJRT_AsyncHostToDeviceTransferManager_TransferData_Args args{
      sizeof(PJRT_AsyncHostToDeviceTransferManager_TransferData_Args),
      nullptr,
      handle_,
      buffer_index,
      0,
      data,
      offset,
      transfer_size,
      is_last_transfer,
      {0, 0, 0, 0, 0, 0, 0},
      nullptr};
  Status st = pjrt_error_to_status(
      GetPjrtApi()->pjrt_async_transfer_manager_transfer_data(&args));
  Event ev_guard(args.done_with_h2d_transfer);
  return st;
}

Status AsyncTransferManager::retrieve_buffer(int32_t buffer_index,
                                             Buffer *out_buffer) noexcept {
  PJRT_AsyncHostToDeviceTransferManager_RetrieveBuffer_Args args{
      sizeof(PJRT_AsyncHostToDeviceTransferManager_RetrieveBuffer_Args),
      nullptr,
      handle_,
      buffer_index,
      0,
      nullptr};
  Status st = pjrt_error_to_status(
      GetPjrtApi()->pjrt_async_transfer_manager_retrieve_buffer(&args));
  *out_buffer = Buffer(args.buffer_out);
  return st;
}

size_t AsyncTransferManager::buffer_size(int32_t buffer_index) const noexcept {
  PJRT_AsyncHostToDeviceTransferManager_BufferSize_Args args{
      sizeof(PJRT_AsyncHostToDeviceTransferManager_BufferSize_Args),
      nullptr,
      handle_,
      buffer_index,
      0,
      0};
  pjrt_ignore_error(
      GetPjrtApi()->pjrt_async_transfer_manager_buffer_size(&args));
  return args.buffer_size;
}

PJRT_Device *AsyncTransferManager::device() const noexcept {
  PJRT_AsyncHostToDeviceTransferManager_Device_Args args{
      sizeof(PJRT_AsyncHostToDeviceTransferManager_Device_Args), nullptr,
      handle_, nullptr};
  pjrt_ignore_error(GetPjrtApi()->pjrt_async_transfer_manager_device(&args));
  return args.device_out;
}

TpuExecutableInspector::TpuExecutableInspector(
    PJRT_Executable *executable) noexcept
    : executable_(executable) {}

size_t TpuExecutableInspector::target_arguments_size() const noexcept {
  PJRT_TpuExecutable_ProtoQuery_Args args{
      sizeof(PJRT_TpuExecutable_ProtoQuery_Args),
      nullptr,
      executable_,
      0,
      0,
      nullptr};
  pjrt_ignore_error(PJRT_TpuExecutable_GetTargetArguments(&args));
  PJRT_Metadata_Destroy_Args del_args{sizeof(PJRT_Metadata_Destroy_Args),
                                      nullptr, args.holder};
  pjrt_ignore_error(PJRT_ExecutableMetadata_Destroy(&del_args));
  return args.serialized_bytes_size;
}

size_t TpuExecutableInspector::hlo_module_with_config_size() const noexcept {
  PJRT_TpuExecutable_ProtoQuery_Args args{
      sizeof(PJRT_TpuExecutable_ProtoQuery_Args),
      nullptr,
      executable_,
      0,
      0,
      nullptr};
  pjrt_ignore_error(PJRT_TpuExecutable_GetHloModuleWithConfig(&args));
  PJRT_Metadata_Destroy_Args del_args{sizeof(PJRT_Metadata_Destroy_Args),
                                      nullptr, args.holder};
  pjrt_ignore_error(PJRT_ExecutableMetadata_Destroy(&del_args));
  return args.serialized_bytes_size;
}

int64_t TpuExecutableInspector::generated_code_size_bytes() const noexcept {
  PJRT_TpuExecutable_GetCompiledMemoryStats_Args args{
      sizeof(PJRT_TpuExecutable_GetCompiledMemoryStats_Args),
      nullptr,
      executable_,
      0,
      0,
      0,
      0,
      0};
  pjrt_ignore_error(PJRT_TpuExecutable_GetCompiledMemoryStats(&args));
  return args.generated_code_size_in_bytes;
}

size_t TpuExecutableInspector::set_and_query_compilation_env(
    size_t field_tag) const noexcept {
  (void)field_tag;
  PJRT_TpuExecutable_SetTpuCompilationEnv_Args set_args{
      sizeof(PJRT_TpuExecutable_SetTpuCompilationEnv_Args), nullptr,
      executable_, nullptr, 0};
  pjrt_ignore_error(PJRT_TpuExecutable_SetTpuCompilationEnv(&set_args));
  PJRT_TpuExecutable_ProtoQuery_Args get_args{
      sizeof(PJRT_TpuExecutable_ProtoQuery_Args),
      nullptr,
      executable_,
      0,
      0,
      nullptr};
  pjrt_ignore_error(
      PJRT_TpuExecutable_GetTpuCompilationEnvFieldAsString(&get_args));
  PJRT_Metadata_Destroy_Args del_args{sizeof(PJRT_Metadata_Destroy_Args),
                                      nullptr, get_args.holder};
  pjrt_ignore_error(PJRT_ExecutableMetadata_Destroy(&del_args));
  return set_args.serialized_env_size + get_args.serialized_bytes_size;
}

size_t TpuExecutableInspector::buffer_assignment_size(
    const LoadedExecutable &loaded) const noexcept {
  return libtpu_rs_executable_buffer_assignment_proto(loaded.raw(), nullptr, 0);
}

ShardingsInspector::ShardingsInspector(PJRT_Executable *executable) noexcept
    : executable_(executable) {}

size_t ShardingsInspector::parameter_sharding_count() const noexcept {
  PJRT_Shardings_PJRT_Executable_Shardings_Args args{
      sizeof(PJRT_Shardings_PJRT_Executable_Shardings_Args),
      nullptr,
      executable_,
      0,
      nullptr,
      nullptr};
  pjrt_ignore_error(PJRT_Shardings_ParameterShardings(&args));
  return args.num_items;
}

size_t ShardingsInspector::output_sharding_count() const noexcept {
  PJRT_Shardings_PJRT_Executable_Shardings_Args args{
      sizeof(PJRT_Shardings_PJRT_Executable_Shardings_Args),
      nullptr,
      executable_,
      0,
      nullptr,
      nullptr};
  pjrt_ignore_error(PJRT_Shardings_OutputShardings(&args));
  return args.num_items;
}

std::string
ShardingsInspector::parameter_sharding_bytes(size_t index) const noexcept {
  PJRT_Shardings_PJRT_Executable_Shardings_Args args{
      sizeof(PJRT_Shardings_PJRT_Executable_Shardings_Args),
      nullptr,
      executable_,
      0,
      nullptr,
      nullptr};
  pjrt_ignore_error(PJRT_Shardings_ParameterShardings(&args));
  if (index >= args.num_items) {
    return "";
  }
  return make_safe_string(args.shardings[index], args.sharding_sizes[index]);
}

std::string
ShardingsInspector::output_sharding_bytes(size_t index) const noexcept {
  PJRT_Shardings_PJRT_Executable_Shardings_Args args{
      sizeof(PJRT_Shardings_PJRT_Executable_Shardings_Args),
      nullptr,
      executable_,
      0,
      nullptr,
      nullptr};
  pjrt_ignore_error(PJRT_Shardings_OutputShardings(&args));
  if (index >= args.num_items) {
    return "";
  }
  return make_safe_string(args.shardings[index], args.sharding_sizes[index]);
}

RawBuffer::RawBuffer(PJRT_RawBuffer *handle) noexcept : handle_(handle) {}

RawBuffer::~RawBuffer() noexcept {
  if (handle_ != nullptr) {
    PJRT_RawBuffer_Destroy_Args args{sizeof(PJRT_RawBuffer_Destroy_Args),
                                     nullptr, handle_};
    pjrt_ignore_error(PJRT_RawBuffer_Destroy(&args));
  }
}

RawBuffer::RawBuffer(RawBuffer &&other) noexcept : handle_(other.handle_) {
  other.handle_ = nullptr;
}

RawBuffer &RawBuffer::operator=(RawBuffer &&other) noexcept {
  PJRT_RawBuffer *next = other.handle_;
  other.handle_ = nullptr;
  if (handle_ != nullptr) {
    PJRT_RawBuffer_Destroy_Args args{sizeof(PJRT_RawBuffer_Destroy_Args),
                                     nullptr, handle_};
    pjrt_ignore_error(PJRT_RawBuffer_Destroy(&args));
  }
  handle_ = next;
  return *this;
}

Status RawBuffer::create_from_buffer(const Buffer &buffer,
                                     RawBuffer *out) noexcept {
  PJRT_RawBuffer_Create_Args args{sizeof(PJRT_RawBuffer_Create_Args), nullptr,
                                  buffer.raw(), nullptr};
  Status st =
      pjrt_error_to_status(PJRT_RawBuffer_CreateRawAliasOfBuffer(&args));
  *out = RawBuffer(args.raw_buffer_out);
  return st;
}

void *RawBuffer::host_pointer() const noexcept {
  PJRT_RawBuffer_GetHostPointer_Args args{
      sizeof(PJRT_RawBuffer_GetHostPointer_Args), nullptr, handle_, nullptr};
  pjrt_ignore_error(PJRT_RawBuffer_GetHostPointer(&args));
  return args.host_pointer_out;
}

size_t RawBuffer::on_device_size_bytes() const noexcept {
  PJRT_RawBuffer_GetOnDeviceSizeInBytes_Args args{
      sizeof(PJRT_RawBuffer_GetOnDeviceSizeInBytes_Args), nullptr, handle_, 0};
  pjrt_ignore_error(PJRT_RawBuffer_GetOnDeviceSizeInBytes(&args));
  return args.on_device_size_in_bytes;
}

PJRT_Memory *RawBuffer::memory_space() const noexcept {
  PJRT_RawBuffer_GetMemorySpace_Args args{
      sizeof(PJRT_RawBuffer_GetMemorySpace_Args), nullptr, handle_, nullptr};
  pjrt_ignore_error(PJRT_RawBuffer_GetMemorySpace(&args));
  return args.memory_space_out;
}

Status RawBuffer::copy_raw_host_to_device(const void *src, int64_t offset,
                                          int64_t transfer_size) noexcept {
  PJRT_RawBuffer_CopyRaw_Args args{sizeof(PJRT_RawBuffer_CopyRaw_Args),
                                   nullptr,
                                   handle_,
                                   const_cast<void *>(src),
                                   offset,
                                   transfer_size,
                                   nullptr};
  Status st = pjrt_error_to_status(PJRT_RawBuffer_CopyRawHostToDevice(&args));
  Event ev_guard(args.event);
  return st;
}

Status
RawBuffer::copy_raw_device_to_host(void *dst, int64_t offset,
                                   int64_t transfer_size) const noexcept {
  PJRT_RawBuffer_CopyRaw_Args args{sizeof(PJRT_RawBuffer_CopyRaw_Args),
                                   nullptr,
                                   handle_,
                                   dst,
                                   offset,
                                   transfer_size,
                                   nullptr};
  Status st = pjrt_error_to_status(PJRT_RawBuffer_CopyRawDeviceToHost(&args));
  Event ev_guard(args.event);
  return st;
}

PJRT_RawBuffer *RawBuffer::raw() const noexcept { return handle_; }

MultiSliceConfig::MultiSliceConfig(
    const PJRT_TopologyDescription *topology) noexcept
    : handle_(nullptr) {
  PJRT_Megascale_CreateDefaultConfig_Args args{
      sizeof(PJRT_Megascale_CreateDefaultConfig_Args), nullptr, topology,
      nullptr};
  pjrt_ignore_error(PJRT_Megascale_CreateDefaultConfig(&args));
  handle_ = args.config_out;
}

MultiSliceConfig::~MultiSliceConfig() noexcept {
  if (handle_ != nullptr) {
    PJRT_MultiSlice_Config_Destroy_Args args{
        sizeof(PJRT_MultiSlice_Config_Destroy_Args), nullptr, handle_};
    pjrt_ignore_error(PJRT_MultiSlice_Config_Destroy(&args));
  }
}

MultiSliceConfig::MultiSliceConfig(MultiSliceConfig &&other) noexcept
    : handle_(other.handle_) {
  other.handle_ = nullptr;
}

MultiSliceConfig &
MultiSliceConfig::operator=(MultiSliceConfig &&other) noexcept {
  PJRT_MultiSlice_Config *next = other.handle_;
  other.handle_ = nullptr;
  if (handle_ != nullptr) {
    PJRT_MultiSlice_Config_Destroy_Args args{
        sizeof(PJRT_MultiSlice_Config_Destroy_Args), nullptr, handle_};
    pjrt_ignore_error(PJRT_MultiSlice_Config_Destroy(&args));
  }
  handle_ = next;
  return *this;
}

size_t MultiSliceConfig::num_slices() const noexcept {
  PJRT_MultiSlice_Config_NumSlices_Args args{
      sizeof(PJRT_MultiSlice_Config_NumSlices_Args), nullptr, handle_, 0};
  pjrt_ignore_error(PJRT_MultiSlice_Config_NumSlices(&args));
  return args.num_slices;
}

size_t MultiSliceConfig::num_devices_per_slice() const noexcept {
  PJRT_MultiSlice_Config_NumDevicesPerSlice_Args args{
      sizeof(PJRT_MultiSlice_Config_NumDevicesPerSlice_Args), nullptr, handle_,
      0, 0};
  pjrt_ignore_error(PJRT_MultiSlice_Config_NumDevicesPerSlice(&args));
  return args.num_devices_per_slice_map;
}

size_t MultiSliceConfig::slice_id() const noexcept {
  PJRT_MultiSlice_Config_SliceId_Args args{
      sizeof(PJRT_MultiSlice_Config_SliceId_Args), nullptr, handle_, 0};
  pjrt_ignore_error(PJRT_MultiSlice_Config_SliceId(&args));
  return args.slice_id;
}

std::string MultiSliceConfig::serialize() const noexcept {
  PJRT_MultiSlice_Config_Serialize_Args args{
      sizeof(PJRT_MultiSlice_Config_Serialize_Args),
      nullptr,
      handle_,
      nullptr,
      0,
      nullptr};
  pjrt_ignore_error(PJRT_MultiSlice_Config_Serialize(&args));
  std::string out =
      make_safe_string(args.serialized_bytes, args.serialized_bytes_size);
  PJRT_Metadata_Destroy_Args del_args{sizeof(PJRT_Metadata_Destroy_Args),
                                      nullptr, args.serialized_config};
  pjrt_ignore_error(PJRT_ExecutableMetadata_Destroy(&del_args));
  return out;
}

PJRT_MultiSlice_Config *MultiSliceConfig::raw() const noexcept {
  return handle_;
}

XlaTransform::XlaTransform() noexcept : name_() {}

XlaTransform::~XlaTransform() noexcept {
  if (!name_.empty()) {
    PJRT_XlaTransform_Unregister_Args args{
        sizeof(PJRT_XlaTransform_Unregister_Args), nullptr, name_.data(),
        name_.size()};
    pjrt_ignore_error(PJRT_XlaTransform_Unregister(&args));
  }
}

XlaTransform::XlaTransform(XlaTransform &&other) noexcept
    : name_(static_cast<std::string &&>(other.name_)) {
  other.name_.clear();
}

XlaTransform &XlaTransform::operator=(XlaTransform &&other) noexcept {
  std::string next = static_cast<std::string &&>(other.name_);
  other.name_.clear();
  if (!name_.empty()) {
    PJRT_XlaTransform_Unregister_Args args{
        sizeof(PJRT_XlaTransform_Unregister_Args), nullptr, name_.data(),
        name_.size()};
    pjrt_ignore_error(PJRT_XlaTransform_Unregister(&args));
  }
  name_ = static_cast<std::string &&>(next);
  return *this;
}

Status XlaTransform::register_pass(std::string_view pass_name,
                                   size_t transform_id,
                                   XlaTransform *out) noexcept {
  PJRT_XlaTransform_Register_Args args{sizeof(PJRT_XlaTransform_Register_Args),
                                       nullptr, pass_name.data(),
                                       pass_name.size(), transform_id};
  Status st = pjrt_error_to_status(PJRT_XlaTransform_Register(&args));
  if (st.is_ok()) {
    XlaTransform guard;
    guard.name_ = std::string(pass_name.data(), pass_name.size());
    *out = static_cast<XlaTransform &&>(guard);
  }
  return st;
}

size_t XlaTransform::registered_count() noexcept {
  PJRT_XlaTransform_List_Args args{sizeof(PJRT_XlaTransform_List_Args), nullptr,
                                   nullptr, 0, nullptr};
  pjrt_ignore_error(PJRT_XlaTransform_List(&args));
  return args.num_names_out;
}

std::string_view XlaTransform::name() const noexcept { return name_; }

Coordinator::Coordinator() noexcept : handle_(libtpu_rs_coordinator_create()) {}

Coordinator::~Coordinator() noexcept { libtpu_rs_coordinator_destroy(handle_); }

Coordinator::Coordinator(Coordinator &&other) noexcept
    : handle_(other.handle_) {
  other.handle_ = nullptr;
}

Coordinator &Coordinator::operator=(Coordinator &&other) noexcept {
  void *next = other.handle_;
  other.handle_ = nullptr;
  libtpu_rs_coordinator_destroy(handle_);
  handle_ = next;
  return *this;
}

Status Coordinator::put_key_value(const char *key,
                                  const std::string &value) noexcept {
  const LibTpuCStatus st = libtpu_rs_coordinator_put_kv(
      handle_, key, reinterpret_cast<const uint8_t *>(value.data()),
      value.size());
  return Status(st);
}

std::string Coordinator::get_key_value(const char *key) const noexcept {
  const size_t len = libtpu_rs_coordinator_get_kv(handle_, key, nullptr, 0);
  if (len == 0) {
    return "";
  }
  std::string out(len, '\0');
  (void)libtpu_rs_coordinator_get_kv(
      handle_, key, reinterpret_cast<uint8_t *>(&out[0]), out.size());
  return out;
}

std::string
Coordinator::invoke_grpc_method(const char *grpc_path,
                                const std::string &req_frame) const noexcept {
  const uint8_t *req_ptr = reinterpret_cast<const uint8_t *>(req_frame.data());
  const size_t len = libtpu_rs_coordinator_invoke_grpc_method(
      handle_, grpc_path, req_ptr, req_frame.size(), nullptr, 0);
  if (len == 0) {
    return "";
  }
  std::string out(len, '\0');
  (void)libtpu_rs_coordinator_invoke_grpc_method(
      handle_, grpc_path, req_ptr, req_frame.size(),
      reinterpret_cast<uint8_t *>(&out[0]), out.size());
  return out;
}

std::string emit_proto_schema(const char *full_message_name) noexcept {
  const size_t len = libtpu_rs_emit_proto_schema(full_message_name, nullptr, 0);
  if (len == 0) {
    return "";
  }
  std::string out(len + 1, '\0');
  (void)libtpu_rs_emit_proto_schema(full_message_name, &out[0], out.size());
  out.resize(len);
  return out;
}

std::string
disassemble_executable_llo(const LoadedExecutable &executable) noexcept {
  const size_t len =
      libtpu_rs_disassemble_executable_llo(executable.raw(), nullptr, 0);
  if (len == 0) {
    return "";
  }
  std::string out(len + 1, '\0');
  (void)libtpu_rs_disassemble_executable_llo(executable.raw(), &out[0],
                                             out.size());
  out.resize(len);
  return out;
}

std::string read_core_dump_json(const uint8_t *raw_bytes,
                                size_t raw_len) noexcept {
  const size_t len = libtpu_rs_read_core_dump(raw_bytes, raw_len, nullptr, 0);
  if (len == 0) {
    return "";
  }
  std::string out(len + 1, '\0');
  (void)libtpu_rs_read_core_dump(raw_bytes, raw_len, &out[0], out.size());
  out.resize(len);
  return out;
}

std::string read_stall_summaries_json(const uint8_t *raw_bytes,
                                      size_t raw_len) noexcept {
  const size_t len =
      libtpu_rs_read_stall_summaries(raw_bytes, raw_len, nullptr, 0);
  if (len == 0) {
    return "";
  }
  std::string out(len + 1, '\0');
  (void)libtpu_rs_read_stall_summaries(raw_bytes, raw_len, &out[0], out.size());
  out.resize(len);
  return out;
}

std::string read_compiler_metadata_json(const uint8_t *raw_bytes,
                                        size_t raw_len) noexcept {
  const size_t len =
      libtpu_rs_read_compiler_metadata(raw_bytes, raw_len, nullptr, 0);
  if (len == 0) {
    return "";
  }
  std::string out(len + 1, '\0');
  (void)libtpu_rs_read_compiler_metadata(raw_bytes, raw_len, &out[0],
                                         out.size());
  out.resize(len);
  return out;
}

Status register_ffi_handler(const char *target_name,
                            XLA_FFI_Handler handler) noexcept {
  const LibTpuCStatus st = libtpu_rs_register_ffi_handler(target_name, handler);
  return Status(st);
}

Status FfiRegistry::register_handler(const char *target_name,
                                     XLA_FFI_Handler handler) noexcept {
  return register_ffi_handler(target_name, handler);
}

std::string
inspect_register_allocation(const LoadedExecutable &executable) noexcept {
  const size_t len =
      libtpu_rs_inspect_register_allocation(executable.raw(), nullptr, 0);
  if (len == 0) {
    return "";
  }
  std::string out(len + 1, '\0');
  (void)libtpu_rs_inspect_register_allocation(executable.raw(), &out[0],
                                              out.size());
  out.resize(len);
  return out;
}

std::string executable_buffer_assignment_proto(
    const LoadedExecutable &executable) noexcept {
  const size_t len = libtpu_rs_executable_buffer_assignment_proto(
      executable.raw(), nullptr, 0);
  if (len == 0) {
    return "";
  }
  std::string out(len, '\0');
  (void)libtpu_rs_executable_buffer_assignment_proto(
      executable.raw(), reinterpret_cast<uint8_t *>(&out[0]), out.size());
  return out;
}

std::string query_chip_config_summary() noexcept {
  const size_t len = libtpu_rs_query_chip_config_summary(nullptr, 0);
  std::string out(len + 1, '\0');
  (void)libtpu_rs_query_chip_config_summary(&out[0], out.size());
  out.resize(len);
  return out;
}

uint32_t compute_ici_route(uint32_t src_x, uint32_t src_y, uint32_t src_z,
                           uint32_t dst_x, uint32_t dst_y, uint32_t dst_z,
                           bool wrap_around) noexcept {
  return libtpu_rs_compute_ici_route(src_x, src_y, src_z, dst_x, dst_y, dst_z,
                                     wrap_around ? 1 : 0);
}

uint64_t lookup_csr_by_path(const char *path) noexcept {
  return libtpu_rs_lookup_csr_by_path(path);
}

std::string lookup_csr_by_offset(uint64_t byte_offset) noexcept {
  const size_t len = libtpu_rs_lookup_csr_by_offset(byte_offset, nullptr, 0);
  if (len == 0) {
    return "";
  }
  std::string out(len + 1, '\0');
  (void)libtpu_rs_lookup_csr_by_offset(byte_offset, &out[0], out.size());
  out.resize(len);
  return out;
}

Status
compile_standard_mlir_bytecode(const Client &client, const char *mlir_source,
                               LoadedExecutable *executable_out) noexcept {
  PJRT_LoadedExecutable *raw_exec = nullptr;
  const LibTpuCStatus st = libtpu_rs_compile_standard_mlir_bytecode(
      const_cast<PJRT_Client *>(client.raw()), mlir_source, &raw_exec);
  *executable_out = LoadedExecutable(raw_exec);
  return Status(st);
}

std::string collect_profiler_tool_data(const char *tool_name) noexcept {
  const size_t len =
      libtpu_rs_profiler_collect_tool_data(tool_name, nullptr, 0);
  if (len == 0) {
    return "";
  }
  std::string out(len, '\0');
  (void)libtpu_rs_profiler_collect_tool_data(
      tool_name, reinterpret_cast<uint8_t *>(&out[0]), out.size());
  return out;
}

size_t verify_protodesc_293_catalog() noexcept {
  size_t count = 0;
  const LibTpuCStatus st = libtpu_rs_verify_all_293_protodesc_catalog(&count);
  libtpu_rs_status_free(st);
  return count;
}

Status execute_multicore_vm(const LoadedExecutable &executable,
                            const uint8_t *core0_in, size_t core0_len,
                            const uint8_t *core1_in, size_t core1_len,
                            uint8_t *out_core0, size_t max_out0,
                            uint64_t *out_sparse_lookups) noexcept {
  const LibTpuCStatus st = libtpu_rs_multicore_vm_execute(
      executable.raw(), core0_in, core0_len, core1_in, core1_len, out_core0,
      max_out0, out_sparse_lookups);
  return Status(st);
}

std::string assemble_llo_vliw(const char *listing) noexcept {
  size_t len = 0;
  const LibTpuCStatus st = libtpu_assemble_llo_vliw(listing, nullptr, 0, &len);
  const int32_t code = st.code;
  libtpu_rs_status_free(st);
  if (code != 0) {
    return "";
  }
  std::string out(len, '\0');
  const LibTpuCStatus st2 = libtpu_assemble_llo_vliw(
      listing, reinterpret_cast<uint8_t *>(&out[0]), out.size(), &len);
  libtpu_rs_status_free(st2);
  return out;
}

std::string disassemble_llo_vliw(const uint8_t *imem_bytes,
                                 size_t imem_len) noexcept {
  const size_t len =
      libtpu_disassemble_llo_vliw(imem_bytes, imem_len, nullptr, 0);
  if (len == 0) {
    return "";
  }
  std::string out(len + 1, '\0');
  (void)libtpu_disassemble_llo_vliw(imem_bytes, imem_len, &out[0], out.size());
  out.resize(len);
  return out;
}

Status service_host_command(const uint8_t *envelope_bytes, size_t envelope_len,
                            uint64_t *out_ack_sync) noexcept {
  const LibTpuCStatus st = libtpu_rs_service_host_command(
      envelope_bytes, envelope_len, out_ack_sync);
  return Status(st);
}

std::string
query_llo_schedule_summary(const LoadedExecutable &executable) noexcept {
  const std::string llo = disassemble_executable_llo(executable);
  if (llo.empty()) {
    return "";
  }
  const std::string regs = inspect_register_allocation(executable);
  const uint32_t hops = compute_ici_route(0, 0, 0, 1, 1, 0, true);
  return llo + "\n" + regs + "\nici_hops=" + std::to_string(hops);
}

std::string
query_rematerialization_report(const LoadedExecutable &executable,
                               uint64_t memory_limit_bytes) noexcept {
  const size_t len = libtpu_rs_query_rematerialization_report(
      executable.raw(), memory_limit_bytes, nullptr, 0);
  if (len == 0) {
    return "";
  }
  std::string out(len + 1, '\0');
  (void)libtpu_rs_query_rematerialization_report(
      executable.raw(), memory_limit_bytes, &out[0], out.size());
  out.resize(len);
  return out;
}

Status execute_barnacore_program(const LoadedExecutable &executable,
                                 int32_t optimizer_algorithm,
                                 uint64_t *out_sparse_ops) noexcept {
  const LibTpuCStatus st = libtpu_rs_execute_barnacore_program(
      executable.raw(), optimizer_algorithm, out_sparse_ops);
  return Status(st);
}

Plugin::Plugin() noexcept : api_(GetPjrtApi()) {
  PJRT_Plugin_Initialize_Args args{sizeof(PJRT_Plugin_Initialize_Args),
                                   nullptr};
  pjrt_ignore_error(api_->pjrt_plugin_initialize(&args));
}

Plugin::~Plugin() noexcept { api_ = nullptr; }

Plugin::Plugin(Plugin &&other) noexcept : api_(other.api_) {
  other.api_ = nullptr;
}

Plugin &Plugin::operator=(Plugin &&other) noexcept {
  api_ = other.api_;
  other.api_ = nullptr;
  return *this;
}

size_t Plugin::attribute_count() const noexcept {
  PJRT_Plugin_Attributes_Args args{sizeof(PJRT_Plugin_Attributes_Args), nullptr,
                                   nullptr, 0};
  pjrt_ignore_error(GetPjrtApi()->pjrt_plugin_attributes(&args));
  return args.num_attributes;
}

const PJRT_Api *Plugin::raw() const noexcept { return api_; }

DeviceDescription::DeviceDescription(
    const PJRT_DeviceDescription *handle) noexcept
    : handle_(handle) {}

DeviceDescription::DeviceDescription(DeviceDescription &&other) noexcept
    : handle_(other.handle_) {
  other.handle_ = nullptr;
}

DeviceDescription &
DeviceDescription::operator=(DeviceDescription &&other) noexcept {
  handle_ = other.handle_;
  other.handle_ = nullptr;
  return *this;
}

int32_t DeviceDescription::id() const noexcept {
  PJRT_DeviceDescription_Id_Args args{sizeof(PJRT_DeviceDescription_Id_Args),
                                      nullptr, handle_, 0, 0};
  pjrt_ignore_error(GetPjrtApi()->pjrt_device_description_id(&args));
  return args.id;
}

int32_t DeviceDescription::process_index() const noexcept {
  PJRT_DeviceDescription_ProcessIndex_Args args{
      sizeof(PJRT_DeviceDescription_ProcessIndex_Args), nullptr, handle_, 0, 0};
  pjrt_ignore_error(GetPjrtApi()->pjrt_device_description_process_index(&args));
  return args.process_index;
}

std::string DeviceDescription::kind() const noexcept {
  PJRT_DeviceDescription_Kind_Args args{
      sizeof(PJRT_DeviceDescription_Kind_Args), nullptr, handle_, nullptr, 0};
  pjrt_ignore_error(GetPjrtApi()->pjrt_device_description_kind(&args));
  return make_safe_string(args.device_kind, args.device_kind_size);
}

std::string DeviceDescription::to_string() const noexcept {
  PJRT_DeviceDescription_ToString_Args args{
      sizeof(PJRT_DeviceDescription_ToString_Args), nullptr, handle_, nullptr,
      0};
  pjrt_ignore_error(GetPjrtApi()->pjrt_device_description_to_string(&args));
  return make_safe_string(args.to_string, args.to_string_size);
}

ExecuteContext::ExecuteContext() noexcept : handle_(nullptr) {
  PJRT_ExecuteContext_Create_Args args{sizeof(PJRT_ExecuteContext_Create_Args),
                                       nullptr, nullptr};
  pjrt_ignore_error(GetPjrtApi()->pjrt_execute_context_create(&args));
  handle_ = args.context;
}

ExecuteContext::~ExecuteContext() noexcept {
  PJRT_ExecuteContext_Destroy_Args args{
      sizeof(PJRT_ExecuteContext_Destroy_Args), nullptr, handle_};
  pjrt_ignore_error(GetPjrtApi()->pjrt_execute_context_destroy(&args));
}

ExecuteContext::ExecuteContext(ExecuteContext &&other) noexcept
    : handle_(other.handle_) {
  other.handle_ = nullptr;
}

ExecuteContext &ExecuteContext::operator=(ExecuteContext &&other) noexcept {
  PJRT_ExecuteContext *next = other.handle_;
  other.handle_ = nullptr;
  PJRT_ExecuteContext_Destroy_Args args{
      sizeof(PJRT_ExecuteContext_Destroy_Args), nullptr, handle_};
  pjrt_ignore_error(GetPjrtApi()->pjrt_execute_context_destroy(&args));
  handle_ = next;
  return *this;
}

PJRT_ExecuteContext *ExecuteContext::raw() const noexcept { return handle_; }

CopyToDeviceStream::CopyToDeviceStream(PJRT_CopyToDeviceStream *handle) noexcept
    : handle_(handle) {}

CopyToDeviceStream::~CopyToDeviceStream() noexcept {
  PJRT_CopyToDeviceStream_Destroy_Args args{
      sizeof(PJRT_CopyToDeviceStream_Destroy_Args), nullptr, handle_};
  pjrt_ignore_error(GetPjrtApi()->pjrt_copy_to_device_stream_destroy(&args));
}

CopyToDeviceStream::CopyToDeviceStream(CopyToDeviceStream &&other) noexcept
    : handle_(other.handle_) {
  other.handle_ = nullptr;
}

CopyToDeviceStream &
CopyToDeviceStream::operator=(CopyToDeviceStream &&other) noexcept {
  PJRT_CopyToDeviceStream *next = other.handle_;
  other.handle_ = nullptr;
  PJRT_CopyToDeviceStream_Destroy_Args args{
      sizeof(PJRT_CopyToDeviceStream_Destroy_Args), nullptr, handle_};
  pjrt_ignore_error(GetPjrtApi()->pjrt_copy_to_device_stream_destroy(&args));
  handle_ = next;
  return *this;
}

Status
CopyToDeviceStream::add_chunk(std::span<const uint8_t> chunk_bytes) noexcept {
  PJRT_Chunk chunk{const_cast<uint8_t *>(chunk_bytes.data()),
                   chunk_bytes.size(), nullptr, nullptr};
  PJRT_CopyToDeviceStream_AddChunk_Args args{
      sizeof(PJRT_CopyToDeviceStream_AddChunk_Args), nullptr, handle_, &chunk,
      nullptr};
  PJRT_Error *err = GetPjrtApi()->pjrt_copy_to_device_stream_add_chunk(&args);
  Event ev(args.transfer_complete);
  (void)ev.await();
  return pjrt_error_to_status(err);
}

int64_t CopyToDeviceStream::total_bytes() const noexcept {
  PJRT_CopyToDeviceStream_TotalBytes_Args args{
      sizeof(PJRT_CopyToDeviceStream_TotalBytes_Args), nullptr, handle_, 0};
  pjrt_ignore_error(
      GetPjrtApi()->pjrt_copy_to_device_stream_total_bytes(&args));
  return args.total_bytes;
}

int64_t CopyToDeviceStream::granule_size() const noexcept {
  PJRT_CopyToDeviceStream_GranuleSize_Args args{
      sizeof(PJRT_CopyToDeviceStream_GranuleSize_Args), nullptr, handle_, 0};
  pjrt_ignore_error(
      GetPjrtApi()->pjrt_copy_to_device_stream_granule_size(&args));
  return args.granule_size_in_bytes;
}

int64_t CopyToDeviceStream::current_bytes() const noexcept {
  PJRT_CopyToDeviceStream_CurrentBytes_Args args{
      sizeof(PJRT_CopyToDeviceStream_CurrentBytes_Args), nullptr, handle_, 0};
  pjrt_ignore_error(
      GetPjrtApi()->pjrt_copy_to_device_stream_current_bytes(&args));
  return args.current_bytes;
}

DlPackTensor::DlPackTensor(const Buffer &buffer) noexcept
    : data_addr_(0), ndim_(buffer.rank()), dtype_(buffer.element_type()),
      device_type_(12) {
  PJRT_Buffer_OpaqueDeviceMemoryDataPointer_Args ptr_args{
      sizeof(PJRT_Buffer_OpaqueDeviceMemoryDataPointer_Args), nullptr,
      buffer.raw(), nullptr};
  pjrt_ignore_error(
      GetPjrtApi()->pjrt_buffer_opaque_device_memory_data_pointer(&ptr_args));
  PJRT_Buffer_UnsafePointer_Args unsafe_args{
      sizeof(PJRT_Buffer_UnsafePointer_Args), nullptr, buffer.raw(), 0};
  pjrt_ignore_error(GetPjrtApi()->pjrt_buffer_unsafe_pointer(&unsafe_args));
  data_addr_ = ptr_args.device_memory_ptr != nullptr
                   ? reinterpret_cast<uintptr_t>(ptr_args.device_memory_ptr)
                   : unsafe_args.buffer_pointer;
}

DlPackTensor::~DlPackTensor() noexcept { data_addr_ = 0; }

DlPackTensor::DlPackTensor(DlPackTensor &&other) noexcept
    : data_addr_(other.data_addr_), ndim_(other.ndim_), dtype_(other.dtype_),
      device_type_(other.device_type_) {
  other.data_addr_ = 0;
  other.ndim_ = 0;
}

DlPackTensor &DlPackTensor::operator=(DlPackTensor &&other) noexcept {
  data_addr_ = other.data_addr_;
  ndim_ = other.ndim_;
  dtype_ = other.dtype_;
  device_type_ = other.device_type_;
  other.data_addr_ = 0;
  other.ndim_ = 0;
  return *this;
}

int32_t DlPackTensor::dlpack_device_type() const noexcept {
  return device_type_;
}

uintptr_t DlPackTensor::data_address() const noexcept { return data_addr_; }

size_t DlPackTensor::ndim() const noexcept { return ndim_; }

DataType DlPackTensor::dtype() const noexcept { return dtype_; }

Result<Phase5Telemetry> query_phase5_telemetry() noexcept {
  Phase5Telemetry snap{};
  (void)libtpu_rs_query_phase5_telemetry(&snap);
  return Result<Phase5Telemetry>(snap);
}

Result<uint32_t> set_autotune_level(uint32_t level) noexcept {
  Status st(libtpu_rs_set_autotune_level(level));
  if (!st.is_ok()) {
    return Result<uint32_t>(static_cast<Status &&>(st));
  }
  return Result<uint32_t>(libtpu_rs_get_autotune_level());
}

uint32_t get_autotune_level() noexcept {
  return libtpu_rs_get_autotune_level();
}

std::string_view version() noexcept {
  return std::string_view(libtpu_rs_version());
}

AbiVersionInfo query_abi_version_info() noexcept {
  const PJRT_Api *api = GetPjrtApi();
  return AbiVersionInfo{api->pjrt_api_version.major_version,
                        api->pjrt_api_version.minor_version,
                        static_cast<uint32_t>(LIBTPU_VERSION_PATCH),
                        static_cast<int64_t>(LIBTPU_RUNTIME_BASE_ABI_VERSION),
                        api->struct_size,
                        version()};
}

std::string_view
stepwatch_attributed_cause_name(StepwatchAttributedCause cause) noexcept {
  return std::string_view(
      libtpu_c11_stepwatch_attributed_cause_name(static_cast<int32_t>(cause)));
}

Result<std::vector<uint8_t>>
execute_strided_gather(const StridedGatherSpec &spec,
                       std::span<const uint8_t> host_src) noexcept {
  if (spec.counts.size() != spec.src_byte_strides.size()) {
    return Result<std::vector<uint8_t>>(
        Status(LibTpuCStatus{3, nullptr},
               "StridedGatherSpec counts/strides mismatch"));
  }
  size_t total_elems = 1U;
  for (size_t cnt : spec.counts) {
    total_elems *= cnt;
  }
  std::vector<uint8_t> out(total_elems * spec.element_size);
  const LibTpuStridedGatherSpec c_spec{
      spec.element_size,    spec.counts.size(), spec.counts.data(),
      spec.src_byte_offset, spec.src_byte_size, spec.src_byte_strides.data()};
  const int32_t rc = libtpu_c11_strided_gather(
      &c_spec, host_src.data(), host_src.size(), out.data(), out.size());
  if (rc != 0) {
    return Result<std::vector<uint8_t>>(
        Status(LibTpuCStatus{rc, nullptr}, "StridedGatherSpec bounds invalid"));
  }
  return Result<std::vector<uint8_t>>(
      static_cast<std::vector<uint8_t> &&>(out));
}

} // namespace libtpu

extern "C" {

const char *libtpu_c11_stepwatch_attributed_cause_name(int32_t cause) {
  static constexpr const char *kNames[8] = {
      "STEPWATCH_CAUSE_UNSPECIFIED",
      "MXLA_HOST_COMPUTE",
      "MXLA_D2H_DMA",
      "MXLA_H2D_DMA",
      "MXLA_DCN_TX",
      "MXLA_DCN_RX",
      "MXLA_ICI_COLLECTIVE",
      "MXLA_SPARSECORE_STALL",
  };
  if (cause < 0 || cause > 7) {
    return kNames[0];
  }
  return kNames[cause];
}

int32_t libtpu_c11_strided_gather(const LibTpuStridedGatherSpec *spec,
                                  const uint8_t *host_src, size_t host_src_len,
                                  uint8_t *out_dst, size_t out_dst_len) {
  if (spec == nullptr || spec->element_size == 0U || spec->rank > 6U) {
    return 3;
  }
  if (spec->rank > 0U &&
      (spec->counts == nullptr || spec->src_byte_strides == nullptr)) {
    return 3;
  }
  if (spec->src_byte_offset < 0 || spec->src_byte_size > host_src_len) {
    return 3;
  }
  size_t total_elems = 1U;
  ptrdiff_t min_delta = 0;
  ptrdiff_t max_delta = 0;
  for (size_t d = 0U; d < spec->rank; ++d) {
    const size_t cnt = spec->counts[d];
    total_elems *= cnt;
    if (cnt > 1U) {
      const ptrdiff_t span =
          static_cast<ptrdiff_t>(cnt - 1U) * spec->src_byte_strides[d];
      if (span < 0) {
        min_delta += span;
      } else {
        max_delta += span;
      }
    }
  }
  const size_t needed_out = total_elems * spec->element_size;
  if (needed_out == 0U) {
    return 0;
  }
  if (host_src == nullptr || out_dst == nullptr || out_dst_len < needed_out) {
    return 3;
  }
  const ptrdiff_t min_off = spec->src_byte_offset + min_delta;
  const ptrdiff_t max_end = spec->src_byte_offset + max_delta +
                            static_cast<ptrdiff_t>(spec->element_size);
  if (min_off < 0 || static_cast<size_t>(max_end) > spec->src_byte_size) {
    return 3;
  }
  size_t coord[6] = {0U, 0U, 0U, 0U, 0U, 0U};
  for (size_t idx = 0U; idx < total_elems; ++idx) {
    ptrdiff_t byte_pos = spec->src_byte_offset;
    for (size_t d = 0U; d < spec->rank; ++d) {
      byte_pos += static_cast<ptrdiff_t>(coord[d]) * spec->src_byte_strides[d];
    }
    std::memcpy(out_dst + idx * spec->element_size,
                host_src + static_cast<size_t>(byte_pos), spec->element_size);
    for (size_t rev = spec->rank; rev > 0U; --rev) {
      const size_t axis = rev - 1U;
      coord[axis] += 1U;
      if (coord[axis] < spec->counts[axis]) {
        break;
      }
      coord[axis] = 0U;
    }
  }
  return 0;
}

} // extern "C"

namespace libtpu {

Result<std::string>
build_megascale_error_digest_test_event(bool is_sparse) noexcept {
  uint8_t scratch[512] = {};
  size_t written = 0U;
  (void)libtpu_rs_build_megascale_error_digest_test_event(
      is_sparse, scratch, sizeof(scratch), &written);
  return Result<std::string>(
      std::string(reinterpret_cast<const char *>(scratch), written));
}

Result<MegascaleErrorDigestEvent>
inspect_megascale_error_digest(int64_t callback_id,
                               std::span<const uint8_t> wire_bytes) noexcept {
  LibTpuMegascaleErrorDigestSummary raw{};
  Status st(libtpu_rs_inspect_megascale_error_digest(
      callback_id, wire_bytes.data(), wire_bytes.size(), &raw));
  if (!st.is_ok()) {
    return Result<MegascaleErrorDigestEvent>(static_cast<Status &&>(st));
  }
  MegascaleErrorDigestEvent ev{
      std::string(raw.first_error_type),
      std::string(raw.potential_cause),
      MegascaleWorkerInfo{std::string(raw.primary_culprit_worker_id),
                          std::string(raw.primary_culprit_hostname),
                          raw.primary_culprit_chip_id,
                          raw.primary_culprit_core_idx,
                          std::string(raw.primary_culprit_location)},
      MegascaleNetworkLink{std::string(raw.faulty_src_worker_id),
                           std::string(raw.faulty_dst_worker_id)},
      MegascaleWorkerError{std::string(raw.first_error_message)},
      raw.culprit_worker_count,
      raw.faulty_link_count,
      raw.worker_error_count,
      raw.first_error_timestamp_ms};
  return Result<MegascaleErrorDigestEvent>(
      static_cast<MegascaleErrorDigestEvent &&>(ev));
}

Result<GraduationTelemetry> query_graduation_telemetry() noexcept {
  GraduationTelemetry snap{};
  (void)libtpu_rs_query_graduation_telemetry(&snap);
  return Result<GraduationTelemetry>(snap);
}

Result<SiliconFrontierTelemetry> query_silicon_frontier_telemetry() noexcept {
  SiliconFrontierTelemetry snap{};
  (void)libtpu_rs_query_silicon_frontier_telemetry(&snap);
  return Result<SiliconFrontierTelemetry>(snap);
}

Result<PmuTelemetrySnapshot>
query_pmu_telemetry_snapshot(uint32_t device_id) noexcept {
  PmuTelemetrySnapshot snap{};
  Status st(libtpu_rs_get_pmu_telemetry_snapshot(device_id, &snap));
  if (!st.is_ok()) {
    return Result<PmuTelemetrySnapshot>(static_cast<Status &&>(st));
  }
  return Result<PmuTelemetrySnapshot>(snap);
}

Result<VfioBar2PinningStats> query_vfio_bar2_stats() noexcept {
  VfioBar2PinningStats stats{};
  (void)libtpu_rs_get_vfio_bar2_stats(&stats);
  return Result<VfioBar2PinningStats>(stats);
}

Result<HardwareSensorTelemetry>
query_hardware_sensor_telemetry(uint32_t device_id) noexcept {
  HardwareSensorTelemetry snap{};
  Status st(libtpu_rs_query_hardware_sensor_telemetry(device_id, &snap));
  if (!st.is_ok()) {
    return Result<HardwareSensorTelemetry>(static_cast<Status &&>(st));
  }
  return Result<HardwareSensorTelemetry>(snap);
}

Result<HostSimdCapabilities> query_host_simd_capabilities() noexcept {
  HostSimdCapabilities caps{};
  (void)libtpu_rs_query_host_simd_capabilities(&caps);
  return Result<HostSimdCapabilities>(caps);
}

Result<std::vector<std::byte>>
compile_to_wgsl_bundle_proto(std::string_view code, std::string_view format,
                             TpuVersion generation, WgslLoweringMode wgsl_mode,
                             uint32_t adapter_feature_mask,
                             uint32_t num_shards) noexcept {
  size_t actual_len = 0U;
  LibTpuLowerWgslBundleArgs args{sizeof(LibTpuLowerWgslBundleArgs),
                                 format.data(),
                                 format.size(),
                                 reinterpret_cast<const uint8_t *>(code.data()),
                                 code.size(),
                                 static_cast<int32_t>(generation),
                                 static_cast<uint32_t>(wgsl_mode),
                                 adapter_feature_mask,
                                 num_shards,
                                 nullptr,
                                 0U,
                                 &actual_len};
  Status st(libtpu_rs_lower_hlo_to_wgsl_bundle_proto(&args));
  if (!st.is_ok()) {
    return Result<std::vector<std::byte>>(static_cast<Status &&>(st));
  }
  std::vector<std::byte> out(actual_len);
  args.out_bytes = reinterpret_cast<uint8_t *>(out.data());
  args.max_out_len = out.size();
  (void)libtpu_rs_lower_hlo_to_wgsl_bundle_proto(&args);
  return Result<std::vector<std::byte>>(
      static_cast<std::vector<std::byte> &&>(out));
}

} // namespace libtpu
