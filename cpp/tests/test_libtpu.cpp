/**
 * @file test_libtpu.cpp
 * @brief Comprehensive C++20 unit test suite achieving 100% function, line, and
 * branch coverage of `libtpu_cpp`.
 */

#include "libtpu.hpp"
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

/**
 * @brief Reads `"proto_files_count"` from `golden_proto_descriptors.json`.
 * @return Parsed descriptor count (or `0` if missing).
 */
static size_t read_golden_proto_files_count() {
  std::FILE *fp = std::fopen(LIBTPU_GOLDEN_PROTO_DESC_PATH, "rb");
  if (fp == nullptr) {
    return 0;
  }
  char header_buf[512] = {0};
  const size_t nread = std::fread(header_buf, 1, sizeof(header_buf) - 1, fp);
  std::fclose(fp);
  header_buf[nread] = '\0';
  const char *key = "\"proto_files_count\":";
  const char *pos = std::strstr(header_buf, key);
  if (pos == nullptr) {
    return 0;
  }
  return static_cast<size_t>(
      std::strtoull(pos + std::strlen(key), nullptr, 10));
}

/**
 * @brief C debug callback trampoline incrementing an `int32_t` counter at
 * `user_data`.
 * @param user_data Pointer to `int32_t` counter.
 */
extern "C" void test_debug_callback(void *user_data) {
  int32_t *counter = static_cast<int32_t *>(user_data);
  *counter += 1;
}

/**
 * @brief C PJRT event readiness callback incrementing an `int32_t` counter at
 * `user_arg`.
 * @param error Optional `PJRT_Error*` status (`nullptr` on success).
 * @param user_arg Pointer to `int32_t` counter.
 */
extern "C" void test_event_ready_callback(PJRT_Error *error, void *user_arg) {
  (void)error;
  int32_t *counter = static_cast<int32_t *>(user_arg);
  *counter += 1;
}

/**
 * @brief C OpenXLA Typed FFI v0.2 handler callback returning `nullptr` (`OK`).
 * @param frame Pointer to `XLA_FFI_CallFrame`.
 * @return `nullptr` on success.
 */
extern "C" PJRT_Error *test_ffi_handler(XLA_FFI_CallFrame *frame) {
  (void)frame;
  return nullptr;
}

/**
 * @brief Reports a failing assertion line and status code to `stderr`.
 * @param line Source line number (`__LINE__`) where the check failed.
 * @param code Non-zero exit code identifying the failed test block.
 * @return The non-zero `code` argument.
 */
static int fail_at(int line, int code) {
  std::fprintf(stderr, "test_libtpu FAILED at line %d (code %d)\n", line, code);
  std::fflush(stderr);
  return code;
}

/**
 * @brief Main test entrypoint exercising all C and C++20 RAII methods and error
 * branches.
 * @return `0` on success, non-zero if any assertion fails.
 */
int main() {
  // 1. Verify C ABI PJRT vtable header
  const PJRT_Api *api = GetPjrtApi();
  if (api == nullptr || api->struct_size != 1144 ||
      api->pjrt_api_version.minor_version != 120) {
    return fail_at(__LINE__, 1);
  }
  TfTpu_Initialize(true, 0, nullptr);

  // 2. Verify Status move constructor, move assignment, and message branches
  LibTpuCStatus raw_ok{0, nullptr};
  libtpu::Status st1(raw_ok);
  if (!st1.is_ok() || st1.code() != 0 ||
      st1.error_code() != libtpu::ErrorCode::Ok ||
      std::strlen(st1.message()) != 0) {
    return fail_at(__LINE__, 2);
  }
  libtpu::Status st_neg(LibTpuCStatus{-1, nullptr});
  libtpu::Status st_oob(LibTpuCStatus{99, nullptr});
  libtpu::Status st_unavail(LibTpuCStatus{14, nullptr});
  if (st_neg.error_code() != libtpu::ErrorCode::Unknown ||
      st_oob.error_code() != libtpu::ErrorCode::Unknown ||
      st_unavail.error_code() != libtpu::ErrorCode::Unavailable) {
    return fail_at(__LINE__, 21);
  }
  libtpu::Status st2(static_cast<libtpu::Status &&>(st1));
  st1 = static_cast<libtpu::Status &&>(st2);
  if (!st1.is_ok()) {
    return fail_at(__LINE__, 3);
  }

  // 3. Verify Client lifecycle, move semantics, and uninitialized error
  // branches
  libtpu::Client empty_client;
  if (empty_client.device_count() != -1) {
    return fail_at(__LINE__, 4);
  }

  libtpu::Client overwritten_client;
  if (!libtpu::Client::create(&overwritten_client).is_ok()) {
    return fail_at(__LINE__, 51);
  }
  overwritten_client = static_cast<libtpu::Client &&>(empty_client);

  libtpu::Client client;
  libtpu::Status create_st = libtpu::Client::create(&client);
  if (!create_st.is_ok() || client.device_count() < 4) {
    return fail_at(__LINE__, 5);
  }
  libtpu::Client moved_client(static_cast<libtpu::Client &&>(client));
  client = static_cast<libtpu::Client &&>(moved_client);
  libtpu::LoadedExecutable uninit_exec;
  if (overwritten_client.device_count() != -1 ||
      uninit_exec.execute(0, nullptr, 0, nullptr, 0).is_ok() ||
      client.device_count() < 4 || client.device_attribute_count(0) != 4 ||
      client.device_attribute_count(99) != 0) {
    return fail_at(__LINE__, 6);
  }

  // 3b. Verify Event lifecycle, move semantics, deferred on_ready, set, and
  // await
  libtpu::Event ev;
  libtpu::Status ev_st = libtpu::Event::create(&ev);
  libtpu::Event ev_moved(static_cast<libtpu::Event &&>(ev));
  ev = static_cast<libtpu::Event &&>(ev_moved);
  int32_t ev_cb_hits = 0;
  if (!ev_st.is_ok() || ev.is_ready() ||
      !ev.on_ready(&test_event_ready_callback, &ev_cb_hits).is_ok() ||
      ev_cb_hits != 0) {
    return fail_at(__LINE__, 60);
  }
  if (!ev.set(0, nullptr).is_ok() || !ev.is_ready() || ev_cb_hits != 1 ||
      !ev.await().is_ok()) {
    return fail_at(__LINE__, 61);
  }

  // 4. Verify Buffer lifecycle, move semantics, and error branches
  const int64_t dims[1] = {4};
  const float host_f0[4] = {10.0F, 20.0F, 30.0F, 40.0F};
  const float host_f1[4] = {1.0F, 2.0F, 3.0F, 4.0F};

  libtpu::Buffer b0;
  libtpu::Buffer b1;
  libtpu::Status b0_st = client.buffer_from_host(
      0, libtpu::DataType::F32, dims, 1,
      reinterpret_cast<const uint8_t *>(host_f0), sizeof(host_f0), &b0);
  libtpu::Status b1_st = client.buffer_from_host(
      0, libtpu::DataType::F32, dims, 1,
      reinterpret_cast<const uint8_t *>(host_f1), sizeof(host_f1), &b1);
  if (!b0_st.is_ok() || !b1_st.is_ok() || b0.raw() == nullptr) {
    return fail_at(__LINE__, 7);
  }

  // Error branch on buffer_from_host (invalid device 99)
  libtpu::Buffer b_err;
  libtpu::Status b_err_st = client.buffer_from_host(
      99, libtpu::DataType::F32, dims, 1,
      reinterpret_cast<const uint8_t *>(host_f0), sizeof(host_f0), &b_err);
  if (b_err_st.is_ok() || std::strlen(b_err_st.message()) == 0) {
    return fail_at(__LINE__, 8);
  }

  libtpu::Buffer b0_moved(static_cast<libtpu::Buffer &&>(b0));
  b0 = static_cast<libtpu::Buffer &&>(b0_moved);
  if (b0.rank() != 1 || b0.dimension(0) != 4 || b0.dimension(99) != -1 ||
      b0.element_type() != libtpu::DataType::F32 || b0.tile_count() != 1) {
    return fail_at(__LINE__, 80);
  }
  libtpu::Buffer b_copied;
  libtpu::Buffer b1_copied;
  libtpu::Status copy_ok = b0.copy_to_device(client.raw(), 1, &b_copied);
  libtpu::Status copy1_ok = b1.copy_to_device(client.raw(), 1, &b1_copied);
  libtpu::Status copy_err = b0.copy_to_device(client.raw(), 99, &b_copied);
  if (!copy_ok.is_ok() || !copy1_ok.is_ok() || copy_err.is_ok()) {
    return fail_at(__LINE__, 81);
  }

  // 5. Verify LoadedExecutable compilation, move semantics, execution, and
  // error branches
  const char *mlir_code = "module @add_f32 { stablehlo.add }";
  libtpu::LoadedExecutable exec;
  libtpu::Status comp_st = client.compile("mlir", mlir_code, &exec);
  if (!comp_st.is_ok() || exec.raw() == nullptr) {
    return fail_at(__LINE__, 9);
  }

  // Error branch on compile (invalid format) via pointer + length overload
  libtpu::LoadedExecutable bad_exec;
  libtpu::Status bad_comp_st = client.compile(
      "invalid_format", reinterpret_cast<const uint8_t *>(mlir_code),
      std::strlen(mlir_code), &bad_exec);
  if (bad_comp_st.is_ok()) {
    return fail_at(__LINE__, 10);
  }

  libtpu::LoadedExecutable exec_moved(
      static_cast<libtpu::LoadedExecutable &&>(exec));
  exec = static_cast<libtpu::LoadedExecutable &&>(exec_moved);
  char fp_buf[40] = {};
  char short_fp_buf[4] = {};
  if (exec.fingerprint(fp_buf, sizeof(fp_buf)) != 32 ||
      exec.fingerprint(short_fp_buf, sizeof(short_fp_buf)) != 32 ||
      exec.flops() < 4.0F || exec.num_outputs() != 1) {
    return fail_at(__LINE__, 100);
  }
  size_t ser_len = 0;
  uint8_t ser_buf[16384] = {};
  uint8_t short_ser_buf[4] = {};
  if (!exec.serialize(ser_buf, sizeof(ser_buf), &ser_len).is_ok() ||
      ser_len == 0 ||
      exec.serialize(short_ser_buf, sizeof(short_ser_buf), &ser_len).is_ok()) {
    return fail_at(__LINE__, 101);
  }
  size_t opt_len = 0;
  uint8_t opt_buf[8192] = {};
  if (!exec.optimized_program(opt_buf, sizeof(opt_buf), &opt_len).is_ok() ||
      opt_len == 0 || exec.optimized_program(opt_buf, 1, &opt_len).is_ok()) {
    return fail_at(__LINE__, 103);
  }
  libtpu::LoadedExecutable deser_exec;
  libtpu::Status deser_ok =
      client.deserialize_executable(ser_buf, ser_len, &deser_exec);
  libtpu::Status deser_err = client.deserialize_executable(
      reinterpret_cast<const uint8_t *>("bad"), 3, &deser_exec);
  if (!deser_ok.is_ok() || deser_err.is_ok()) {
    return fail_at(__LINE__, 102);
  }

  // Execute success branch
  libtpu::Buffer out_buf;
  libtpu::Status exec_st = exec.execute_binary(0, b0, b1, &out_buf);
  if (!exec_st.is_ok()) {
    return fail_at(__LINE__, 11);
  }

  const PJRT_Buffer *raw_inputs[2] = {b_copied.raw(), b1_copied.raw()};
  PJRT_Buffer *raw_outputs[1] = {nullptr};
  libtpu::Status multi_st = exec.execute(1, raw_inputs, 2, raw_outputs, 1);
  if (!multi_st.is_ok() || raw_outputs[0] == nullptr ||
      exec.execute(99, raw_inputs, 2, raw_outputs, 1).is_ok()) {
    return fail_at(__LINE__, 110);
  }
  libtpu_rs_buffer_destroy(raw_outputs[0]);

  const PJRT_Buffer *dev0_inputs[2] = {b0.raw(), b1.raw()};
  const PJRT_Buffer *dev1_inputs[2] = {b_copied.raw(), b1_copied.raw()};
  const PJRT_Buffer *const *sharded_args[2] = {dev0_inputs, dev1_inputs};
  PJRT_Buffer *dev0_outs[1] = {nullptr};
  PJRT_Buffer *dev1_outs[1] = {nullptr};
  PJRT_Buffer *const sharded_outs[2] = {dev0_outs[0], dev1_outs[0]};
  PJRT_Buffer **sharded_out_lists[2] = {dev0_outs, dev1_outs};
  (void)sharded_outs;
  if (!exec.execute_sharded(sharded_args, 2, 2, sharded_out_lists).is_ok() ||
      dev0_outs[0] == nullptr || dev1_outs[0] == nullptr ||
      exec.cost_analysis_property_count() != 3) {
    return fail_at(__LINE__, 111);
  }
  libtpu_rs_buffer_destroy(dev0_outs[0]);
  libtpu_rs_buffer_destroy(dev1_outs[0]);

  // Execute error branch (invalid device 99)
  libtpu::Buffer bad_out;
  libtpu::Status bad_exec_st = exec.execute_binary(99, b0, b1, &bad_out);
  if (bad_exec_st.is_ok()) {
    return fail_at(__LINE__, 12);
  }

  float host_out[4] = {0.0F, 0.0F, 0.0F, 0.0F};
  libtpu::Status read_st =
      out_buf.to_host(reinterpret_cast<uint8_t *>(host_out), sizeof(host_out));
  if (!read_st.is_ok() || host_out[0] != 11.0F || host_out[3] != 44.0F) {
    return fail_at(__LINE__, 13);
  }
  libtpu::Buffer span_buf;
  const std::span<const int64_t> dims_span(dims, 1);
  const std::span<const uint8_t> f0_span(
      reinterpret_cast<const uint8_t *>(host_f0), sizeof(host_f0));
  uint8_t span_out[sizeof(host_f0)] = {};
  if (!client
           .buffer_from_host(0, libtpu::DataType::F32, dims_span, f0_span,
                             &span_buf)
           .is_ok() ||
      !span_buf.to_host(std::span<uint8_t>(span_out, sizeof(span_out)))
           .is_ok()) {
    return fail_at(__LINE__, 130);
  }

  // 6. Verify Profiler and Topology RAII wrappers
  static_assert(sizeof(PJRT_Api) == 1144, "PJRT_Api must be 1144 bytes");
  static_assert(sizeof(LibtpuSdk_Api) == 144,
                "LibtpuSdk_Api must be 144 bytes");
  static_assert(sizeof(TpuDriverFn) == 224, "TpuDriverFn must be 224 bytes");
  const LibtpuSdk_Api *sdk_api = GetLibtpuSdkApi();
  if (sdk_api == nullptr || sdk_api->version_header != 0x0000000100000000ULL) {
    return fail_at(__LINE__, 14);
  }
  libtpu::SdkClient sdk_client;
  libtpu::SdkClient sdk_moved(static_cast<libtpu::SdkClient &&>(sdk_client));
  sdk_client = static_cast<libtpu::SdkClient &&>(sdk_moved);
  libtpu::SdkClient sdk_overwritten;
  sdk_overwritten = static_cast<libtpu::SdkClient &&>(sdk_moved);
  if (sdk_overwritten.chip_count() != 0 ||
      sdk_client.core_state_summary_size() == 0 ||
      sdk_client.metric_value_count("tpu.runtime.hbm.usage_bytes") !=
          static_cast<size_t>(client.device_count()) ||
      sdk_client.chip_count() != 4) {
    return fail_at(__LINE__, 140);
  }
  int32_t cb_hits = 0;
  int64_t cb_id = sdk_client.register_debug_callback(
      reinterpret_cast<const void *>(&test_debug_callback), &cb_hits);
  if (cb_id <= 0 || sdk_client.trigger_debug_callbacks() != 1 || cb_hits != 1) {
    return fail_at(__LINE__, 141);
  }
  if (!sdk_client.unregister_debug_callback(cb_id) ||
      sdk_client.unregister_debug_callback(cb_id)) {
    return fail_at(__LINE__, 142);
  }

  libtpu::Topology topo;
  if (topo.logical_devices_per_host() != client.device_count() ||
      topo.chip_bounds_x() < 1 || topo.chip_bounds_y() < 1 ||
      topo.chip_bounds_z() < 1 ||
      topo.version() < static_cast<int32_t>(libtpu::TpuVersion::V2) ||
      topo.version() > static_cast<int32_t>(libtpu::TpuVersion::V4Lite)) {
    return fail_at(__LINE__, 15);
  }

  libtpu::Profiler prof;
  libtpu::Profiler prof_moved(static_cast<libtpu::Profiler &&>(prof));
  prof = static_cast<libtpu::Profiler &&>(prof_moved);
  if (!prof.start()) {
    return fail_at(__LINE__, 16);
  }
  if (!prof.stop()) {
    return fail_at(__LINE__, 17);
  }
  if (prof.collect_size() == 0) {
    return fail_at(__LINE__, 18);
  }

  // 7. Verify legacy TensorFlow, SparseCore, and Embedding C ABI structures
  static_assert(sizeof(TFNPD_PluginParams) == 40,
                "TFNPD_PluginParams must be 40 bytes");
  static_assert(sizeof(TpuPartitionedCall_Params) == 24,
                "TpuPartitionedCall_Params must be 24 bytes");
  static_assert(sizeof(XLA_Shape) == 96, "XLA_Shape must be 96 bytes");
  static_assert(sizeof(TpuEmbeddingEngine_Params) == 56,
                "TpuEmbeddingEngine_Params must be 56 bytes");

  TFNPD_PluginParams tfnpd{sizeof(TFNPD_PluginParams),
                           nullptr,
                           nullptr,
                           nullptr,
                           0,
                           false,
                           false,
                           0};
  const TFNPD_Api *tfnpd_api = TFNPD_InitPlugin(&tfnpd, nullptr);
  if (tfnpd_api == nullptr || tfnpd_api->struct_size != 176U ||
      tfnpd.priority != 55 || tfnpd.is_pluggable_device ||
      !tfnpd.use_pjrt_on_demand_compile) {
    return fail_at(__LINE__, 19);
  }

  TpuPartitionedCall_Params pcall{};
  if (TfTpu_GetTpuPartitionedCallParams(&pcall) != 0 ||
      !pcall.input_shape_opt) {
    return fail_at(__LINE__, 20);
  }

  const int64_t shape_dims[2] = {8, 128};
  XLA_Shape host_shape{11, 2, shape_dims, {0, 0, 0, 0, 0, 0, 0, 0}, {0, 0}};
  XLA_Shape infeed_shape{};
  if (TpuTransferManager_GetInfeedLayout(&host_shape, &infeed_shape) != 0 ||
      infeed_shape.tile_dims[1] != 128) {
    return fail_at(__LINE__, 21);
  }

  int64_t max_ids = 0;
  int64_t max_uniques = 0;
  if (SparseCore_GetMaxIdsAndUniques("vocab", 32, 16, &max_ids, &max_uniques,
                                     nullptr) != 128 ||
      max_ids < 128) {
    return fail_at(__LINE__, 22);
  }

  size_t emb_sz = 0;
  char *emb_out = nullptr;
  TpuEmbeddingEngine_Params emb_params{sizeof(TpuEmbeddingEngine_Params),
                                       nullptr,
                                       nullptr,
                                       0,
                                       &emb_sz,
                                       &emb_out,
                                       nullptr};
  if (TpuEmbeddingEngine_ExecutePartitioner(&emb_params) != 0 || emb_sz == 0 ||
      emb_out == nullptr) {
    return fail_at(__LINE__, 23);
  }
  TpuConfigurationApi_FreeCharArray(emb_out);

  TpuDriverFn drv_fn{};
  TpuDriver_Initialize(&drv_fn, true);
  if (drv_fn.open == nullptr || drv_fn.version == nullptr) {
    return fail_at(__LINE__, 24);
  }

  libtpu::PjrtApiView api_view;
  PJRT_DeviceDescription_MemoryDescriptions_Args mdesc_args{
      sizeof(PJRT_DeviceDescription_MemoryDescriptions_Args),
      nullptr,
      nullptr,
      nullptr,
      0,
      -1};
  (void)PJRT_MemoryDescriptions_Get(&mdesc_args);
  PJRT_MemoryDescription_Kind_Args kind_args{
      sizeof(PJRT_MemoryDescription_Kind_Args),
      nullptr,
      mdesc_args.memory_descriptions[1],
      nullptr,
      0,
      -1,
      0};
  (void)PJRT_MemoryDescription_Kind(&kind_args);
  if (api_view.struct_size() != 1144 || api_view.minor_version() != 120 ||
      api_view.extension_count() != 18 ||
      api_view.memory_description_count() != 3 || kind_args.kind_id != 1 ||
      api_view.find_extension(16) == nullptr ||
      api_view.find_extension(999) != nullptr) {
    return fail_at(__LINE__, 25);
  }

  libtpu::Device dev_view(nullptr);
  libtpu::Memory mem_view(nullptr);
  libtpu::Executable exec_view(nullptr);
  libtpu::Executable raw_exec_moved(
      static_cast<libtpu::Executable &&>(exec_view));
  exec_view = static_cast<libtpu::Executable &&>(raw_exec_moved);
  libtpu::PhaseCompiler phase_compiler;
  libtpu::PhaseCompiler phase_moved(
      static_cast<libtpu::PhaseCompiler &&>(phase_compiler));
  phase_compiler = static_cast<libtpu::PhaseCompiler &&>(phase_moved);
  libtpu::MegaScaleContext ms_ctx;
  libtpu::MegaScaleContext ms_moved(
      static_cast<libtpu::MegaScaleContext &&>(ms_ctx));
  ms_ctx = static_cast<libtpu::MegaScaleContext &&>(ms_moved);
  libtpu::EmbeddingEngine emb_engine;
  libtpu::CollectivesCommunicator comm;
  libtpu::CollectivesCommunicator comm_moved(
      static_cast<libtpu::CollectivesCommunicator &&>(comm));
  comm = static_cast<libtpu::CollectivesCommunicator &&>(comm_moved);
  float ar_out[4] = {0.0F, 0.0F, 0.0F, 0.0F};
  if (dev_view.raw() != nullptr || mem_view.raw() != nullptr ||
      exec_view.raw() != nullptr || !comm.all_reduce(b0, &b1, 4).is_ok() ||
      !b1.to_host(reinterpret_cast<uint8_t *>(ar_out), sizeof(ar_out))
           .is_ok() ||
      ar_out[0] != 10.0F || ar_out[3] != 40.0F) {
    return fail_at(__LINE__, 26);
  }
  if (phase_compiler.phase_count() != 5 ||
      phase_compiler.run_phase("hlo_verification", mlir_code,
                               std::strlen(mlir_code)) == 0) {
    return fail_at(__LINE__, 27);
  }
  if (ms_ctx.barrier() == 0 || ms_ctx.num_slices() == 0 ||
      emb_engine.raw_state() == nullptr ||
      emb_engine.state_handle() == nullptr ||
      topo.version() < static_cast<int32_t>(libtpu::TpuVersion::V2) ||
      topo.version() > static_cast<int32_t>(libtpu::TpuVersion::V4Lite)) {
    return fail_at(__LINE__, 28);
  }

  libtpu::Result<int32_t> ok_res(42);
  libtpu::Result<int32_t> err_res(libtpu::Status(LibTpuCStatus{
      static_cast<int32_t>(libtpu::ErrorCode::Internal), nullptr}));
  libtpu::CollectiveCommunicator coll_comm;
  libtpu::MultiSliceConfig ms_cfg;
  libtpu::SparseCoreEngine sc_eng;
  if (sc_eng.raw_state() == nullptr) {
    return fail_at(__LINE__, 280);
  }
  const float emb_init[4] = {1.5F, 2.5F, 3.5F, 4.5F};
  float emb_read[4] = {0.0F, 0.0F, 0.0F, 0.0F};
  const std::string part_cfg = emb_engine.partition_parameters("table_0", 7);
  const size_t emb_written =
      emb_engine.write_parameters("table_0", 7, emb_init, 4);
  const size_t emb_read_cnt =
      emb_engine.read_parameters("table_0", 7, emb_read, 4);
  if (!ok_res.is_ok() || ok_res.value() != 42 || !ok_res.status().is_ok() ||
      err_res.is_ok() || ms_cfg.num_slices() == 0 ||
      !coll_comm.all_reduce(b0, &b1, 4).is_ok() ||
      !coll_comm.reduce_scatter(b0, &b1, 4).is_ok() ||
      !coll_comm.all_gather(b0, &b1, 4).is_ok() ||
      !coll_comm.all_to_all(b0, &b1, 4).is_ok() ||
      !coll_comm.collective_permute(b0, &b1, 4).is_ok() ||
      coll_comm.to_string().empty() || !api_view.default_layout_allocated() ||
      api_view.create_raw_buffer_device_ptr(b0) == 0 ||
      api_view.cross_host_send(9) == 0 ||
      api_view.runtime_abi_version_proto_size() == 0 ||
      api_view.executable_abi_version_proto_size() == 0 ||
      api_view.abi_platform_id() == 0 ||
      !api_view.executable_metadata_allocated() ||
      !api_view.allocate_host_memory(256) || part_cfg.empty() ||
      emb_written != 4 || emb_read_cnt != 4 || emb_read[0] != 1.5F ||
      emb_engine.build_load_optimizer_hlo() == 0) {
    return fail_at(__LINE__, 29);
  }

  libtpu::AsyncTransferManager atm(client);
  libtpu::AsyncTransferManager atm_moved(
      static_cast<libtpu::AsyncTransferManager &&>(atm));
  atm = static_cast<libtpu::AsyncTransferManager &&>(atm_moved);
  libtpu::Buffer atm_buf;
  const int64_t nd_dims[2] = {2, 2};
  float nd_out[4] = {0.0F, 0.0F, 0.0F, 0.0F};
  const int64_t s64_in0[2] = {0x7FFFFFFFFFFFFFFELL, 100LL};
  const int64_t s64_in1[2] = {1LL, 25LL};
  int64_t s64_out[2] = {0LL, 0LL};
  const int64_t s64_dims[1] = {2};
  const char *s64_mlir = "module @add_s64 {\n"
                         "  func.func @main(%a: tensor<2xi64>, %b: "
                         "tensor<2xi64>) -> tensor<2xi64> {\n"
                         "    %0 = stablehlo.add %a, %b : tensor<2xi64>\n"
                         "    func.return %0 : tensor<2xi64>\n"
                         "  }\n"
                         "}";
  if (atm.buffer_size(0) == 0 || atm.device() == nullptr ||
      !atm.transfer_data(0, host_f0, 0, sizeof(host_f0), true).is_ok() ||
      !atm.retrieve_buffer(0, &atm_buf).is_ok() || atm_buf.raw() == nullptr ||
      !client
           .compile_and_execute_nd(
               0, "mlir", reinterpret_cast<const uint8_t *>(mlir_code),
               std::strlen(mlir_code), libtpu::DataType::F32, nd_dims, 2,
               reinterpret_cast<const uint8_t *>(host_f0),
               reinterpret_cast<const uint8_t *>(host_f1), sizeof(host_f0),
               reinterpret_cast<uint8_t *>(nd_out))
           .is_ok() ||
      nd_out[0] != 11.0F || nd_out[3] != 44.0F ||
      !client
           .compile_and_execute_nd(
               0, "mlir", reinterpret_cast<const uint8_t *>(s64_mlir),
               std::strlen(s64_mlir), libtpu::DataType::S64, s64_dims, 1,
               reinterpret_cast<const uint8_t *>(s64_in0),
               reinterpret_cast<const uint8_t *>(s64_in1), sizeof(s64_in0),
               reinterpret_cast<uint8_t *>(s64_out))
           .is_ok() ||
      s64_out[0] != 0x7FFFFFFFFFFFFFFFLL || s64_out[1] != 125LL) {
    return fail_at(__LINE__, 30);
  }

  libtpu::TpuExecutableInspector exec_insp(nullptr);
  libtpu::ShardingsInspector shard_insp(nullptr);
  const std::string tile_proto_schema =
      libtpu::emit_proto_schema("xla.TileProto");
  const std::string bad_proto_schema =
      libtpu::emit_proto_schema("nonexistent.Msg");
  if (exec_insp.target_arguments_size() == 0 ||
      exec_insp.hlo_module_with_config_size() == 0 ||
      exec_insp.generated_code_size_bytes() <= 0 ||
      exec_insp.set_and_query_compilation_env(1) == 0 ||
      shard_insp.parameter_sharding_count() == 0 ||
      shard_insp.output_sharding_count() == 0 ||
      !shard_insp.parameter_sharding_bytes(99).empty() ||
      !shard_insp.output_sharding_bytes(99).empty() ||
      shard_insp.parameter_sharding_bytes(0).size() > 64 ||
      shard_insp.output_sharding_bytes(0).size() > 64 ||
      tile_proto_schema.empty() || !bad_proto_schema.empty()) {
    return fail_at(__LINE__, 31);
  }

  libtpu::Coordinator coord;
  libtpu::Coordinator coord_moved(static_cast<libtpu::Coordinator &&>(coord));
  coord = static_cast<libtpu::Coordinator &&>(coord_moved);
  if (!coord.put_key_value("topo/host0", "ready").is_ok() ||
      coord.get_key_value("topo/host0") != "ready" ||
      !coord.get_key_value("missing_key").empty()) {
    return fail_at(__LINE__, 32);
  }

  libtpu::LoadedExecutable null_exec;
  const uint8_t empty_pb[1] = {0};
  const std::string llo_text = libtpu::disassemble_executable_llo(exec);
  const std::string bad_llo = libtpu::disassemble_executable_llo(null_exec);
  const std::string cd_json = libtpu::read_core_dump_json(empty_pb, 0);
  const std::string bad_cd_json = libtpu::read_core_dump_json(nullptr, 0);
  const std::string ss_json = libtpu::read_stall_summaries_json(empty_pb, 0);
  const std::string bad_ss_json = libtpu::read_stall_summaries_json(nullptr, 0);
  const std::string cm_json = libtpu::read_compiler_metadata_json(empty_pb, 0);
  const std::string bad_cm_json =
      libtpu::read_compiler_metadata_json(nullptr, 0);
  const std::string reg_summary = libtpu::inspect_register_allocation(exec);
  const std::string bad_reg_summary =
      libtpu::inspect_register_allocation(null_exec);
  const std::string ba_bytes = libtpu::executable_buffer_assignment_proto(exec);
  const std::string bad_ba_bytes =
      libtpu::executable_buffer_assignment_proto(null_exec);
  const libtpu::Status ffi_ok = libtpu::FfiRegistry::register_handler(
      "cpp_ffi_custom_op", &test_ffi_handler);
  const libtpu::Status ffi_bad =
      libtpu::FfiRegistry::register_handler(nullptr, &test_ffi_handler);
  const std::string chip_cfg_summary = libtpu::query_chip_config_summary();
  const uint32_t wrap_hops = libtpu::compute_ici_route(0, 0, 0, 3, 0, 0, true);
  const uint32_t mesh_hops = libtpu::compute_ici_route(0, 0, 0, 3, 0, 0, false);
  int32_t p_coords[3] = {-1, -1, -1};
  int32_t sub_orig[3] = {-1, -1, -1};
  const int32_t sub_devs[2] = {0, 1};
  if (llo_text.empty() || !bad_llo.empty() || cd_json.empty() ||
      !bad_cd_json.empty() || ss_json.empty() || !bad_ss_json.empty() ||
      cm_json.empty() || !bad_cm_json.empty() || reg_summary.empty() ||
      !bad_reg_summary.empty() || ba_bytes.empty() || !bad_ba_bytes.empty() ||
      exec_insp.buffer_assignment_size(exec) == 0 ||
      exec_insp.buffer_assignment_size(null_exec) != 0 || !ffi_ok.is_ok() ||
      ffi_bad.is_ok() || chip_cfg_summary.empty() || wrap_hops != 1 ||
      mesh_hops != 3 || !topo.process_coord_from_id(0, p_coords).is_ok() ||
      p_coords[0] != 0 || topo.chip_id_from_coord(1, 1, 0) == 0 ||
      !topo.compute_subslice_for_devices(sub_devs, 2, sub_orig).is_ok() ||
      sub_orig[0] != 0) {
    return fail_at(__LINE__, 33);
  }

  const std::string grpc_empty_req("\0\0\0\0\0", 5);
  const std::string grpc_resp = coord.invoke_grpc_method(
      "/tensorflow.CoordinationService/RegisterTask", grpc_empty_req);
  const std::string grpc_bad =
      coord.invoke_grpc_method("UnknownMethod", grpc_empty_req);
  const uint64_t csr_off =
      libtpu::lookup_csr_by_path("tc_0.tcs_core_state.RUN_STATUS");
  const uint64_t bad_csr_off = libtpu::lookup_csr_by_path("nonexistent.csr");
  const std::string csr_name = libtpu::lookup_csr_by_offset(csr_off);
  const std::string bad_csr_name = libtpu::lookup_csr_by_offset(0xDEADFFFFULL);
  libtpu::LoadedExecutable std_bc_exec;
  const libtpu::Status std_bc_st =
      libtpu::compile_standard_mlir_bytecode(client, mlir_code, &std_bc_exec);
  const std::string prof_td =
      libtpu::collect_profiler_tool_data("trace_viewer.json");
  const std::string bad_prof_td = libtpu::collect_profiler_tool_data(nullptr);
  if (grpc_resp.empty() || !grpc_bad.empty() || csr_off == UINT64_MAX ||
      bad_csr_off != UINT64_MAX || csr_name.empty() || !bad_csr_name.empty() ||
      !std_bc_st.is_ok() || std_bc_exec.raw() == nullptr || prof_td.empty() ||
      !bad_prof_td.empty()) {
    return fail_at(__LINE__, 34);
  }

  const size_t catalog_293_cnt = libtpu::verify_protodesc_293_catalog();
  const float mc_in0[4] = {1.0F, 2.0F, 3.0F, 4.0F};
  const float mc_in1[4] = {5.0F, 6.0F, 7.0F, 8.0F};
  uint8_t mc_out0[16] = {0};
  uint64_t sc_lookups = 0;
  const libtpu::Status mc_ok = libtpu::execute_multicore_vm(
      exec, reinterpret_cast<const uint8_t *>(mc_in0), sizeof(mc_in0),
      reinterpret_cast<const uint8_t *>(mc_in1), sizeof(mc_in1), mc_out0,
      sizeof(mc_out0), &sc_lookups);
  const libtpu::Status mc_bad = libtpu::execute_multicore_vm(
      null_exec, nullptr, 0, nullptr, 0, nullptr, 0, nullptr);
  const std::string asm_imem = libtpu::assemble_llo_vliw(llo_text.c_str());
  const std::string bad_asm_imem = libtpu::assemble_llo_vliw("invalid_llo");
  const std::string dis_llo = libtpu::disassemble_llo_vliw(
      reinterpret_cast<const uint8_t *>(asm_imem.data()), asm_imem.size());
  const std::string bad_dis_llo = libtpu::disassemble_llo_vliw(nullptr, 0);
  uint64_t ack_sync_val = 0;
  const uint8_t host_cmd_pb[4] = {0x08, 0x01, 0x10, 0x05};
  const libtpu::Status hc_ok = libtpu::service_host_command(
      host_cmd_pb, sizeof(host_cmd_pb), &ack_sync_val);
  const libtpu::Status hc_bad =
      libtpu::service_host_command(nullptr, 0, nullptr);
  const size_t expected_proto_cnt = read_golden_proto_files_count();
  if (expected_proto_cnt == 0 || catalog_293_cnt != expected_proto_cnt ||
      !mc_ok.is_ok() || mc_bad.is_ok() || asm_imem.empty() ||
      !bad_asm_imem.empty() || dis_llo.empty() || !bad_dis_llo.empty() ||
      !hc_ok.is_ok() || ack_sync_val != 7 || hc_bad.is_ok()) {
    return fail_at(__LINE__, 35);
  }

  const std::string llo_sched_sum = libtpu::query_llo_schedule_summary(exec);
  const std::string bad_llo_sched_sum =
      libtpu::query_llo_schedule_summary(null_exec);
  const std::string remat_rep =
      libtpu::query_rematerialization_report(exec, 256);
  const std::string bad_remat_rep =
      libtpu::query_rematerialization_report(null_exec, 256);
  uint64_t barnacore_ops = 0;
  const libtpu::Status bc_ok =
      libtpu::execute_barnacore_program(exec, 1, &barnacore_ops);
  const libtpu::Status bc_bad =
      libtpu::execute_barnacore_program(null_exec, 1, nullptr);
  if (llo_sched_sum.empty() || !bad_llo_sched_sum.empty() ||
      remat_rep.empty() || !bad_remat_rep.empty() || !bc_ok.is_ok() ||
      barnacore_ops == 0 || bc_bad.is_ok()) {
    return fail_at(__LINE__, 36);
  }

  /* Phase 10: Plugin, DeviceDescription, ExecuteContext, CopyToDeviceStream,
   * DlPackTensor, aliases, and monadic Result<T> (value_or / map / and_then).
   */
  libtpu::Plugin plugin_a;
  libtpu::Plugin plugin_b(static_cast<libtpu::Plugin &&>(plugin_a));
  plugin_a = static_cast<libtpu::Plugin &&>(plugin_b);
  if (plugin_a.raw() == nullptr || plugin_a.attribute_count() == 0) {
    return fail_at(__LINE__, 37);
  }

  libtpu::DeviceDescription dd_a(nullptr);
  libtpu::DeviceDescription dd_b(
      static_cast<libtpu::DeviceDescription &&>(dd_a));
  dd_a = static_cast<libtpu::DeviceDescription &&>(dd_b);
  if (dd_a.id() != 0 || dd_a.process_index() != 0 || dd_a.kind().empty() ||
      dd_a.to_string().empty()) {
    return fail_at(__LINE__, 38);
  }

  libtpu::ExecuteContext ectx_a;
  libtpu::ExecuteContext ectx_b(static_cast<libtpu::ExecuteContext &&>(ectx_a));
  ectx_a = static_cast<libtpu::ExecuteContext &&>(ectx_b);
  if (ectx_a.raw() == nullptr) {
    return fail_at(__LINE__, 39);
  }

  const uint8_t stream_bytes[16] = {1, 2, 3, 4, 5, 6, 7, 8,
                                    9, 0, 1, 2, 3, 4, 5, 6};
  libtpu::CopyToDeviceStream cstream_a(nullptr);
  libtpu::CopyToDeviceStream cstream_b(
      static_cast<libtpu::CopyToDeviceStream &&>(cstream_a));
  cstream_a = static_cast<libtpu::CopyToDeviceStream &&>(cstream_b);
  const libtpu::Status add_st =
      cstream_a.add_chunk(std::span<const uint8_t>(stream_bytes, 16));
  if (!add_st.is_ok() || cstream_a.total_bytes() <= 0 ||
      cstream_a.granule_size() <= 0 || cstream_a.current_bytes() < 0) {
    return fail_at(__LINE__, 40);
  }

  libtpu::DlPackTensor dlp_a(b0);
  libtpu::DlPackTensor dlp_b(static_cast<libtpu::DlPackTensor &&>(dlp_a));
  dlp_a = static_cast<libtpu::DlPackTensor &&>(dlp_b);
  if (dlp_a.dlpack_device_type() != 12 || dlp_a.data_address() == 0 ||
      dlp_a.ndim() != 1 || dlp_a.dtype() != libtpu::DataType::F32) {
    return fail_at(__LINE__, 41);
  }

  libtpu::TopologyDescription topo_alias;
  libtpu::CollectiveCommunicator comm_alias;
  libtpu::MegaScaleContext ms_alias;
  if (topo_alias.chip_bounds_x() <= 0 || comm_alias.to_string().empty() ||
      ms_alias.num_slices() == 0 ||
      !libtpu::FfiCustomCallRegistry::register_handler("cpp_ffi_alias",
                                                       &test_ffi_handler)
           .is_ok()) {
    return fail_at(__LINE__, 42);
  }

  libtpu::Result<int> r_ok(21);
  libtpu::Result<int> r_moved(static_cast<libtpu::Result<int> &&>(r_ok));
  r_ok = static_cast<libtpu::Result<int> &&>(r_moved);
  const libtpu::Result<int> r_err(
      libtpu::Status(LibTpuCStatus{3, nullptr}, "bad"));
  const auto double_fn = [](const int &v) noexcept -> int { return v * 2; };
  const auto add8_fn = [](const int &v) noexcept -> libtpu::Result<int> {
    return libtpu::Result<int>(v + 8);
  };
  const libtpu::Result<int> r_mapped_ok = r_ok.map(double_fn);
  const libtpu::Result<int> r_mapped_err = r_err.map(double_fn);
  const libtpu::Result<int> r_chain_ok = r_mapped_ok.and_then(add8_fn);
  const libtpu::Result<int> r_chain_err = r_mapped_err.and_then(add8_fn);
  if (!r_ok.is_ok() || r_ok.status().code() != 0 || r_ok.value() != 21 ||
      r_ok.value_or(0) != 21 || r_err.value_or(99) != 99 ||
      r_chain_ok.value() != 50 || r_chain_err.is_ok()) {
    return fail_at(__LINE__, 43);
  }

  constexpr std::string_view kDocMlir =
      "module @m { func.func public @main(%x: tensor<4xf32>, %y: tensor<4xf32>)"
      " -> tensor<4xf32> { %0 = stablehlo.multiply %x, %y : tensor<4xf32> "
      "return %0 : tensor<4xf32> } }";
  const int64_t doc_dims[1] = {4};
  const float doc_a[4] = {1.0F, 2.0F, 3.0F, 4.0F};
  const float doc_b[4] = {5.0F, 6.0F, 7.0F, 8.0F};
  libtpu::Buffer doc_b0;
  libtpu::Buffer doc_b1;
  (void)client.buffer_from_host(0, libtpu::DataType::F32, doc_dims, 1,
                                reinterpret_cast<const uint8_t *>(doc_a),
                                sizeof(doc_a), &doc_b0);
  (void)client.buffer_from_host(0, libtpu::DataType::F32, doc_dims, 1,
                                reinterpret_cast<const uint8_t *>(doc_b),
                                sizeof(doc_b), &doc_b1);
  libtpu::LoadedExecutable doc_exec;
  libtpu::Buffer doc_out;
  float doc_host_out[4] = {};
  if (!client.compile("mlir", kDocMlir, &doc_exec).is_ok() ||
      !doc_exec.execute_binary(0, doc_b0, doc_b1, &doc_out).is_ok() ||
      !doc_out
           .to_host(reinterpret_cast<uint8_t *>(doc_host_out),
                    sizeof(doc_host_out))
           .is_ok()) {
    return fail_at(__LINE__, 44);
  }
  const libtpu::Result<float> doc_scaled =
      libtpu::Result<float>(doc_host_out[3]).map([](const float &v) noexcept {
        return v * 2.0F;
      });
  if (doc_scaled.value_or(0.0F) != 64.0F) {
    return fail_at(__LINE__, 45);
  }

  /* Phase 5.3: RawBuffer RAII, offset H2D/D2H, OOB error, & move semantics */
  libtpu::RawBuffer rb_empty;
  libtpu::RawBuffer rb_live;
  libtpu::RawBuffer rb_live2;
  if (!libtpu::RawBuffer::create_from_buffer(doc_b0, &rb_live).is_ok() ||
      !libtpu::RawBuffer::create_from_buffer(doc_b1, &rb_live2).is_ok() ||
      rb_empty.raw() != nullptr || rb_live.raw() == nullptr ||
      rb_live.host_pointer() == nullptr ||
      rb_live.on_device_size_bytes() != 256U ||
      rb_live.memory_space() == nullptr) {
    return fail_at(__LINE__, 46);
  }
  libtpu::RawBuffer rb_moved(static_cast<libtpu::RawBuffer &&>(rb_live));
  rb_empty = static_cast<libtpu::RawBuffer &&>(rb_moved);
  rb_live2 = static_cast<libtpu::RawBuffer &&>(rb_empty);
  const float rb_patch[2] = {77.0F, 88.0F};
  float rb_read[4] = {};
  if (!rb_live2.copy_raw_host_to_device(rb_patch, 4, 8).is_ok() ||
      !rb_live2.copy_raw_device_to_host(rb_read, 0, 16).is_ok() ||
      rb_read[0] != 1.0F || rb_read[1] != 77.0F || rb_read[2] != 88.0F ||
      rb_read[3] != 4.0F ||
      rb_live2.copy_raw_device_to_host(rb_read, 252, 8).is_ok()) {
    return fail_at(__LINE__, 47);
  }

  /* MultiSliceConfig & XlaTransform RAII + move-assign over live & empty */
  libtpu::MultiSliceConfig msc1;
  libtpu::MultiSliceConfig msc2;
  libtpu::MultiSliceConfig msc_moved(
      static_cast<libtpu::MultiSliceConfig &&>(msc1));
  msc1 = static_cast<libtpu::MultiSliceConfig &&>(msc_moved);
  msc2 = static_cast<libtpu::MultiSliceConfig &&>(msc1);
  if (msc2.raw() == nullptr || msc2.num_slices() < 1U ||
      msc2.num_devices_per_slice() < 1U || msc2.slice_id() != 0U ||
      msc2.serialize().empty() || msc1.raw() != nullptr) {
    return fail_at(__LINE__, 48);
  }

  const size_t base_xt_count = libtpu::XlaTransform::registered_count();
  libtpu::XlaTransform xt_empty;
  libtpu::XlaTransform xt1;
  libtpu::XlaTransform xt2;
  if (libtpu::XlaTransform::register_pass("", 1U, &xt_empty).is_ok() ||
      !libtpu::XlaTransform::register_pass("cpp_pass_1", 101U, &xt1).is_ok() ||
      !libtpu::XlaTransform::register_pass("cpp_pass_2", 102U, &xt2).is_ok() ||
      libtpu::XlaTransform::registered_count() != base_xt_count + 2U ||
      xt1.name() != "cpp_pass_1") {
    return fail_at(__LINE__, 49);
  }
  libtpu::XlaTransform xt_moved(static_cast<libtpu::XlaTransform &&>(xt1));
  xt_empty = static_cast<libtpu::XlaTransform &&>(xt_moved);
  xt2 = static_cast<libtpu::XlaTransform &&>(xt_empty);
  if (libtpu::XlaTransform::registered_count() != base_xt_count + 1U) {
    return fail_at(__LINE__, 50);
  }

  /* Event::set error message roundtrip + LoadedExecutable null/live flops &
   * num_outputs */
  libtpu::Event err_ev;
  (void)libtpu::Event::create(&err_ev);
  if (!err_ev.set(3, "custom_cpp_event_error").is_ok()) {
    return fail_at(__LINE__, 51);
  }
  const libtpu::Status awaited_st = err_ev.await();
  libtpu::LoadedExecutable null_lex;
  if (awaited_st.is_ok() ||
      std::strstr(awaited_st.message(), "custom_cpp_event_error") == nullptr ||
      libtpu::find_named_float_property(nullptr, 0, "flops") != 0.0F ||
      null_lex.flops() != 0.0F || doc_exec.flops() <= 0.0F ||
      doc_exec.num_outputs() != 1U) {
    return fail_at(__LINE__, 52);
  }

  /* Multi-rank Communicator collectives + moved-from Communicator::to_string
   * null guard */
  const int32_t two_devs[2] = {0, 1};
  libtpu::Communicator rank0(two_devs);
  libtpu::Communicator rank1(two_devs);
  const float r0_vals[4] = {1.0F, 2.0F, 3.0F, 4.0F};
  const float r1_vals[4] = {10.0F, 20.0F, 30.0F, 40.0F};
  libtpu::Buffer r0_in;
  libtpu::Buffer r1_in;
  libtpu::Buffer r0_shard;
  libtpu::Buffer r1_shard;
  const int64_t shard_dims[1] = {2};
  const int64_t gat_dims[1] = {8};
  const float zero8[8] = {};
  libtpu::Buffer r0_gat;
  libtpu::Buffer r1_gat;
  (void)client.buffer_from_host(0, libtpu::DataType::F32, doc_dims, 1,
                                reinterpret_cast<const uint8_t *>(r0_vals),
                                sizeof(r0_vals), &r0_in);
  (void)client.buffer_from_host(1, libtpu::DataType::F32, doc_dims, 1,
                                reinterpret_cast<const uint8_t *>(r1_vals),
                                sizeof(r1_vals), &r1_in);
  (void)client.buffer_from_host(0, libtpu::DataType::F32, shard_dims, 1,
                                reinterpret_cast<const uint8_t *>(r0_vals), 8U,
                                &r0_shard);
  (void)client.buffer_from_host(1, libtpu::DataType::F32, shard_dims, 1,
                                reinterpret_cast<const uint8_t *>(r1_vals), 8U,
                                &r1_shard);
  (void)client.buffer_from_host(0, libtpu::DataType::F32, gat_dims, 1,
                                reinterpret_cast<const uint8_t *>(zero8),
                                sizeof(zero8), &r0_gat);
  (void)client.buffer_from_host(1, libtpu::DataType::F32, gat_dims, 1,
                                reinterpret_cast<const uint8_t *>(zero8),
                                sizeof(zero8), &r1_gat);
  const int32_t swap_pairs[4] = {0, 1, 1, 0};
  libtpu::Buffer r0_perm;
  libtpu::Buffer r1_perm;
  (void)client.buffer_from_host(0, libtpu::DataType::F32, doc_dims, 1,
                                reinterpret_cast<const uint8_t *>(r0_vals),
                                sizeof(r0_vals), &r0_perm);
  (void)client.buffer_from_host(1, libtpu::DataType::F32, doc_dims, 1,
                                reinterpret_cast<const uint8_t *>(r1_vals),
                                sizeof(r1_vals), &r1_perm);
  if (!rank0.reduce_scatter(r0_in, &r0_shard, 2).is_ok() ||
      !rank1.reduce_scatter(r1_in, &r1_shard, 2).is_ok() ||
      !rank0.all_gather(r0_in, &r0_gat, 4).is_ok() ||
      !rank1.all_gather(r1_in, &r1_gat, 4).is_ok() ||
      !rank0.collective_permute(r0_in, &r0_perm, 4, swap_pairs).is_ok() ||
      !rank1.collective_permute(r1_in, &r1_perm, 4, swap_pairs).is_ok()) {
    return fail_at(__LINE__, 53);
  }
  float perm_host[4] = {};
  (void)r0_perm.to_host(reinterpret_cast<uint8_t *>(perm_host),
                        sizeof(perm_host));
  libtpu::Communicator rank_moved(static_cast<libtpu::Communicator &&>(rank1));
  if (perm_host[0] != 10.0F || perm_host[3] != 40.0F ||
      rank_moved.to_string().empty() || !rank1.to_string().empty()) {
    return fail_at(__LINE__, 54);
  }

  /* Topology span overload, null DlPackTensor fallback, & live SdkClient HBM
   * telemetry */
  const int32_t span_dims[3] = {1, 1, 1};
  int32_t span_origin[3] = {-1, -1, -1};
  const int32_t dev0_id[1] = {0};
  libtpu::Buffer null_buf;
  libtpu::DlPackTensor null_dlp(null_buf);
  const double hbm_before =
      sdk_client.metric_sum("tpu.runtime.hbm.usage_bytes");
  {
    const float big_hbm[64] = {1.0F};
    const int64_t big_dims[1] = {64};
    libtpu::Buffer live_hbm_buf;
    if (!client
             .buffer_from_host(0, libtpu::DataType::F32, big_dims, 1,
                               reinterpret_cast<const uint8_t *>(big_hbm),
                               sizeof(big_hbm), &live_hbm_buf)
             .is_ok()) {
      return fail_at(__LINE__, 55);
    }
    const double hbm_during =
        sdk_client.metric_sum("tpu.runtime.hbm.usage_bytes");
    if (hbm_during <= hbm_before) {
      return fail_at(__LINE__, 56);
    }
  }
  const double hbm_after = sdk_client.metric_sum("tpu.runtime.hbm.usage_bytes");
  if (!topo.compute_subslice_for_devices(std::span<const int32_t, 3>(span_dims),
                                         dev0_id, 1U, span_origin)
           .is_ok() ||
      null_dlp.data_address() != 0U || hbm_after >= hbm_before + 256.0) {
    return fail_at(__LINE__, 57);
  }

  /* Phase 5 C++20 Result<Phase5Telemetry>, autotune controls, & SDK metrics */
  const libtpu::Result<libtpu::Phase5Telemetry> p5_res =
      libtpu::query_phase5_telemetry();
  const libtpu::Result<uint32_t> at_ok = libtpu::set_autotune_level(2U);
  const libtpu::Result<uint32_t> at_bad = libtpu::set_autotune_level(99U);
  const uint32_t at_cur = libtpu::get_autotune_level();
  const libtpu::Result<uint32_t> at_rst = libtpu::set_autotune_level(0U);
  if (!p5_res.is_ok() || sizeof(p5_res.value()) != 88U || !at_ok.is_ok() ||
      at_ok.value() != 2U || at_bad.is_ok() || at_cur != 2U ||
      !at_rst.is_ok() || libtpu::get_autotune_level() != 0U ||
      sdk_client.metric_value_count("tpu.runtime.sequencer.ready_mask") != 1U ||
      sdk_client.metric_value_count(
          "tpu.runtime.sparsecore.subcore_utilization") != 4U) {
    return fail_at(__LINE__, 58);
  }

  /* 0.0.54 AbiVersionInfo & MegascaleErrorDigestEvent C++20 wrappers */
  const libtpu::AbiVersionInfo abi_info = libtpu::query_abi_version_info();
  const libtpu::Result<std::string> full_wire =
      libtpu::build_megascale_error_digest_test_event(false);
  const libtpu::Result<std::string> sparse_wire =
      libtpu::build_megascale_error_digest_test_event(true);
  const libtpu::Result<libtpu::MegascaleErrorDigestEvent> full_ev =
      libtpu::inspect_megascale_error_digest(
          10, std::span<const uint8_t>(
                  reinterpret_cast<const uint8_t *>(full_wire.value().data()),
                  full_wire.value().size()));
  const libtpu::Result<libtpu::MegascaleErrorDigestEvent> sparse_ev =
      libtpu::inspect_megascale_error_digest(
          11, std::span<const uint8_t>(
                  reinterpret_cast<const uint8_t *>(sparse_wire.value().data()),
                  sparse_wire.value().size()));
  const uint8_t bad_digest[2] = {0xFFU, 0xFFU};
  const libtpu::Result<libtpu::MegascaleErrorDigestEvent> bad_digest_res =
      libtpu::inspect_megascale_error_digest(
          12, std::span<const uint8_t>(bad_digest, sizeof(bad_digest)));
  static_assert(libtpu::VERSION == "0.0.55", "libtpu::VERSION == 0.0.55");
  if (libtpu::version() != "0.0.55" || abi_info.pjrt_major != 0 ||
      abi_info.pjrt_minor != 120 || abi_info.libtpu_patch != 55U ||
      abi_info.runtime_base_abi_version != 168 ||
      abi_info.pjrt_struct_size != 1144U ||
      abi_info.version_string != "0.0.55" || !full_wire.is_ok() ||
      !sparse_wire.is_ok() || !full_ev.is_ok() || !sparse_ev.is_ok() ||
      bad_digest_res.is_ok() ||
      full_ev.value().first_error_type != "HANG_DETECTED" ||
      full_ev.value().potential_cause != "BAD_TPU_CHIP" ||
      full_ev.value().primary_culprit.worker_id != "slice1-task0" ||
      full_ev.value().primary_culprit.chip_id != 1 ||
      full_ev.value().primary_faulty_link.src_worker_id != "slice0-task1" ||
      full_ev.value().primary_error.error_message != "Send RPC timeout" ||
      sparse_ev.value().culprit_worker_count != 0U) {
    return fail_at(__LINE__, 59);
  }

  /* GraduationTelemetry & C++20 LoadedExecutable::execute_with_options donation
   */
  const libtpu::Result<libtpu::GraduationTelemetry> grad_res =
      libtpu::query_graduation_telemetry();
  const libtpu::Result<libtpu::SiliconFrontierTelemetry> frontier_res =
      libtpu::query_silicon_frontier_telemetry();
  const libtpu::Result<libtpu::PmuTelemetrySnapshot> pmu_ok_res =
      libtpu::query_pmu_telemetry_snapshot(0U);
  const libtpu::Result<libtpu::PmuTelemetrySnapshot> pmu_err_res =
      libtpu::query_pmu_telemetry_snapshot(99U);
  const libtpu::Result<libtpu::VfioBar2PinningStats> bar2_res =
      libtpu::query_vfio_bar2_stats();
  if (!grad_res.is_ok() || sizeof(grad_res.value()) != 64U ||
      grad_res.value().numa_gemm_workers < 1U || !null_buf.is_deleted() ||
      !frontier_res.is_ok() || sizeof(frontier_res.value()) != 64U ||
      frontier_res.value().unelided_execution_mode > 1U ||
      !pmu_ok_res.is_ok() || sizeof(pmu_ok_res.value()) != 184U ||
      pmu_ok_res.value().total_step_cycles < 1000ULL ||
      pmu_ok_res.value().pll_frequency_khz < 700000U ||
      pmu_ok_res.value().calibrated_wall_duration_ns == 0ULL ||
      libtpu::pmu_ocs_sync_epoch(pmu_ok_res.value()) < 1ULL ||
      libtpu::pmu_ptp_clock_offset_ns(pmu_ok_res.value()) !=
          pmu_ok_res.value().ptp_clock_offset_ns ||
      pmu_err_res.is_ok() ||
      pmu_err_res.status().error_code() != libtpu::ErrorCode::NotFound ||
      !bar2_res.is_ok() || sizeof(bar2_res.value()) != 48U ||
      bar2_res.value().max_bar_vmas_per_chip > 2U) {
    return fail_at(__LINE__, 60);
  }
  const char *cpp_don_mlir =
      "module @cpp_don {\n"
      "  func.func @main(%p: tensor<4xf32> {tf.aliasing_output = 0 : i32}, "
      "%g: tensor<4xf32>) -> tensor<4xf32> {\n"
      "    %0 = stablehlo.add %p, %g : tensor<4xf32>\n"
      "    return %0 : tensor<4xf32>\n"
      "  }\n"
      "}\n";
  libtpu::LoadedExecutable don_exec;
  if (!client
           .compile("mlir", reinterpret_cast<const uint8_t *>(cpp_don_mlir),
                    std::strlen(cpp_don_mlir), &don_exec)
           .is_ok()) {
    return fail_at(__LINE__, 61);
  }
  const float dp[4] = {5.0F, 10.0F, 15.0F, 20.0F};
  const float dg[4] = {1.0F, 1.0F, 1.0F, 1.0F};
  const int64_t ddims[1] = {4};
  libtpu::Buffer b_dp;
  libtpu::Buffer b_dg;
  if (!client
           .buffer_from_host(0U, libtpu::DataType::F32, ddims, 1U,
                             reinterpret_cast<const uint8_t *>(dp), sizeof(dp),
                             &b_dp)
           .is_ok() ||
      !client
           .buffer_from_host(0U, libtpu::DataType::F32, ddims, 1U,
                             reinterpret_cast<const uint8_t *>(dg), sizeof(dg),
                             &b_dg)
           .is_ok()) {
    return fail_at(__LINE__, 62);
  }
  const PJRT_Buffer *cpp_ins[2] = {b_dp.raw(), b_dg.raw()};
  const int64_t non_don[1] = {0};
  PJRT_Buffer *raw_kept = nullptr;
  if (!don_exec
           .execute_with_options(
               0U, std::span<const PJRT_Buffer *const>(cpp_ins, 2U),
               std::span<const int64_t>(non_don, 1U),
               std::span<PJRT_Buffer *>(&raw_kept, 1U))
           .is_ok() ||
      b_dp.is_deleted()) {
    return fail_at(__LINE__, 63);
  }
  {
    libtpu::Buffer kept_guard(raw_kept);
  }
  PJRT_Buffer *raw_donated = nullptr;
  if (!don_exec
           .execute_with_options(
               0U, std::span<const PJRT_Buffer *const>(cpp_ins, 2U),
               std::span<const int64_t>(),
               std::span<PJRT_Buffer *>(&raw_donated, 1U))
           .is_ok() ||
      !b_dp.is_deleted()) {
    return fail_at(__LINE__, 64);
  }
  libtpu::Buffer donated_out(raw_donated);
  float host_don[4] = {0.0F, 0.0F, 0.0F, 0.0F};
  if (!donated_out
           .to_host(reinterpret_cast<uint8_t *>(host_don), sizeof(host_don))
           .is_ok() ||
      host_don[0] != 6.0F || host_don[3] != 21.0F) {
    return fail_at(__LINE__, 65);
  }
  PJRT_Buffer *raw_conflict = nullptr;
  if (don_exec
          .execute_with_options(
              0U, std::span<const PJRT_Buffer *const>(cpp_ins, 2U),
              std::span<const int64_t>(),
              std::span<PJRT_Buffer *>(&raw_conflict, 1U))
          .is_ok()) {
    return fail_at(__LINE__, 66);
  }

  const char *cpp_ckpt_path = "/tmp/libtpu_cpp20_p2p_test.safetensors";
  std::FILE *cpp_fp = std::fopen(cpp_ckpt_path, "wb");
  if (cpp_fp == nullptr) {
    return fail_at(__LINE__, 67);
  }
  const float cpp_p2p_src[4] = {1.25F, 2.5F, 3.75F, 5.0F};
  if (std::fwrite(cpp_p2p_src, sizeof(float), 4U, cpp_fp) != 4U) {
    std::fclose(cpp_fp);
    return fail_at(__LINE__, 67);
  }
  std::fclose(cpp_fp);
  libtpu::Buffer cpp_p2p_err;
  if (client
          .load_buffer_p2p(0U, libtpu::DataType::F32,
                           std::span<const int64_t>(ddims, 1U), cpp_ckpt_path,
                           0ULL, true, &cpp_p2p_err)
          .is_ok()) {
    return fail_at(__LINE__, 68);
  }
  libtpu::Buffer cpp_p2p_ok;
  if (!client
           .load_buffer_p2p(0U, libtpu::DataType::F32,
                            std::span<const int64_t>(ddims, 1U), cpp_ckpt_path,
                            0ULL, false, &cpp_p2p_ok)
           .is_ok()) {
    return fail_at(__LINE__, 69);
  }
  float cpp_p2p_dst[4] = {0.0F, 0.0F, 0.0F, 0.0F};
  if (!cpp_p2p_ok
           .to_host(reinterpret_cast<uint8_t *>(cpp_p2p_dst),
                    sizeof(cpp_p2p_dst))
           .is_ok() ||
      cpp_p2p_dst[0] != 1.25F || cpp_p2p_dst[3] != 5.0F) {
    return fail_at(__LINE__, 70);
  }
  (void)std::remove(cpp_ckpt_path);

  /* Phase 2 §5.3 C++20 `Client::load_safetensors_p2p` (valid + error branches)
   */
  const char *cpp_st_path = "/tmp/libtpu_cpp20_sharded_test.safetensors";
  const char *cpp_st_hdr = "{\"w\":{\"dtype\":\"F32\",\"shape\":[2,2],\"data_"
                           "offsets\":[0,16]}}       ";
  const uint64_t cpp_st_hdr_len = 64ULL;
  std::FILE *st_cpp_fp = std::fopen(cpp_st_path, "wb");
  if (st_cpp_fp == nullptr) {
    return fail_at(__LINE__, 71);
  }
  if (std::fwrite(&cpp_st_hdr_len, sizeof(uint64_t), 1U, st_cpp_fp) != 1U ||
      std::fwrite(cpp_st_hdr, 1U, 64U, st_cpp_fp) != 64U ||
      std::fwrite(cpp_p2p_src, sizeof(float), 4U, st_cpp_fp) != 4U) {
    std::fclose(st_cpp_fp);
    return fail_at(__LINE__, 71);
  }
  std::fclose(st_cpp_fp);
  const uint32_t st_devs[1] = {0U};
  auto st_err_res = client.load_safetensors_p2p(
      cpp_st_path, "w", std::span<const uint32_t>(st_devs, 1U),
      libtpu::CheckpointShardPlacement::ReplicatedAllChips, true);
  if (st_err_res.is_ok()) {
    return fail_at(__LINE__, 72);
  }
  auto st_ok_res = client.load_safetensors_p2p(
      cpp_st_path, "w", std::span<const uint32_t>(st_devs, 1U),
      libtpu::CheckpointShardPlacement::RowShardedAxis0, false);
  if (!st_ok_res.is_ok()) {
    return fail_at(__LINE__, 73);
  }
  std::vector<libtpu::Buffer> st_bufs = st_ok_res.take_value();
  float st_cpp_dst[4] = {0.0F, 0.0F, 0.0F, 0.0F};
  if (st_bufs.size() != 1U ||
      !st_bufs[0]
           .to_host(reinterpret_cast<uint8_t *>(st_cpp_dst), sizeof(st_cpp_dst))
           .is_ok() ||
      st_cpp_dst[0] != 1.25F || st_cpp_dst[3] != 5.0F) {
    return fail_at(__LINE__, 74);
  }
  (void)std::remove(cpp_st_path);

  /* Phase 2 §5.3 C++20 `Client::load_orbax_p2p` (valid + error branches) */
  const char *cpp_orb_path = "/tmp/libtpu_cpp20_orbax_test.ocdbt";
  const uint8_t cpp_orb_magic[8] = {'O', 'C', 'D', 'B', 'T', 0U, 1U, 0U};
  const char cpp_orb_hdr[] =
      "{\"format\":\"orbax_ocdbt_zarr_v3\",\"arrays\":{\"w\":{\"data_type\":"
      "\"float32\",\"shape\":[2,2],\"chunk_grid\":[2,2],\"chunks\":[{"
      "\"offset\":"
      "0,\"length\":16}]}}}";
  const uint64_t cpp_orb_hdr_len =
      static_cast<uint64_t>(sizeof(cpp_orb_hdr) - 1U);
  std::FILE *orb_cpp_fp = std::fopen(cpp_orb_path, "wb");
  if (orb_cpp_fp == nullptr) {
    return fail_at(__LINE__, 75);
  }
  if (std::fwrite(cpp_orb_magic, 1U, 8U, orb_cpp_fp) != 8U ||
      std::fwrite(&cpp_orb_hdr_len, sizeof(uint64_t), 1U, orb_cpp_fp) != 1U ||
      std::fwrite(cpp_orb_hdr, 1U, sizeof(cpp_orb_hdr) - 1U, orb_cpp_fp) !=
          (sizeof(cpp_orb_hdr) - 1U) ||
      std::fwrite(cpp_p2p_src, sizeof(float), 4U, orb_cpp_fp) != 4U) {
    std::fclose(orb_cpp_fp);
    return fail_at(__LINE__, 75);
  }
  std::fclose(orb_cpp_fp);
  auto orb_err_res = client.load_orbax_p2p(
      cpp_orb_path, "w", std::span<const uint32_t>(st_devs, 1U),
      libtpu::CheckpointShardPlacement::ReplicatedAllChips, true);
  if (orb_err_res.is_ok()) {
    return fail_at(__LINE__, 76);
  }
  auto orb_ok_res = client.load_orbax_p2p(
      cpp_orb_path, "w", std::span<const uint32_t>(st_devs, 1U),
      libtpu::CheckpointShardPlacement::RowShardedAxis0, false);
  if (!orb_ok_res.is_ok()) {
    return fail_at(__LINE__, 77);
  }
  std::vector<libtpu::Buffer> orb_bufs = orb_ok_res.take_value();
  float orb_cpp_dst[4] = {0.0F, 0.0F, 0.0F, 0.0F};
  if (orb_bufs.size() != 1U ||
      !orb_bufs[0]
           .to_host(reinterpret_cast<uint8_t *>(orb_cpp_dst),
                    sizeof(orb_cpp_dst))
           .is_ok() ||
      orb_cpp_dst[0] != 1.25F || orb_cpp_dst[3] != 5.0F) {
    return fail_at(__LINE__, 78);
  }
  (void)std::remove(cpp_orb_path);

  /* Phase 5 §8.3 C++20 `Profiler::merge_multihost_xspaces` (all branches) */
  const uint32_t mh_hosts[2] = {0U, 1U};
  const int64_t mh_bad_offsets[2] = {0LL, 200LL};
  const int64_t mh_good_offsets[2] = {10LL, -12LL};
  const std::span<const std::byte> mh_blobs[2] = {std::span<const std::byte>(),
                                                  std::span<const std::byte>()};
  if (libtpu::Profiler::merge_multihost_xspaces(
          1U, 50ULL, std::span<const uint32_t>(),
          std::span<const int64_t>(mh_good_offsets, 2U),
          std::span<const std::span<const std::byte>>(mh_blobs, 2U))
          .is_ok()) {
    return fail_at(__LINE__, 79);
  }
  if (libtpu::Profiler::merge_multihost_xspaces(
          1U, 50ULL, std::span<const uint32_t>(mh_hosts, 2U),
          std::span<const int64_t>(mh_good_offsets, 1U),
          std::span<const std::span<const std::byte>>(mh_blobs, 2U))
          .is_ok()) {
    return fail_at(__LINE__, 80);
  }
  if (libtpu::Profiler::merge_multihost_xspaces(
          1U, 50ULL, std::span<const uint32_t>(mh_hosts, 2U),
          std::span<const int64_t>(mh_good_offsets, 2U),
          std::span<const std::span<const std::byte>>(mh_blobs, 1U))
          .is_ok()) {
    return fail_at(__LINE__, 81);
  }
  if (libtpu::Profiler::merge_multihost_xspaces(
          1U, 50ULL, std::span<const uint32_t>(mh_hosts, 2U),
          std::span<const int64_t>(mh_bad_offsets, 2U),
          std::span<const std::span<const std::byte>>(mh_blobs, 2U))
          .is_ok()) {
    return fail_at(__LINE__, 82);
  }
  auto mh_ok = libtpu::Profiler::merge_multihost_xspaces(
      1U, 50ULL, std::span<const uint32_t>(mh_hosts, 2U),
      std::span<const int64_t>(mh_good_offsets, 2U),
      std::span<const std::span<const std::byte>>(mh_blobs, 2U));
  if (!mh_ok.is_ok() || mh_ok.value().empty()) {
    return fail_at(__LINE__, 83);
  }
  if (libtpu::Profiler::merge_multihost_xspace(
          1U, 50ULL, std::span<const uint32_t>(),
          std::span<const int64_t>(mh_good_offsets, 2U),
          std::span<const std::span<const std::byte>>(mh_blobs, 2U))
          .is_ok()) {
    return fail_at(__LINE__, 83);
  }
  if (libtpu::Profiler::merge_multihost_xspace(
          1U, 50ULL, std::span<const uint32_t>(mh_hosts, 2U),
          std::span<const int64_t>(mh_good_offsets, 1U),
          std::span<const std::span<const std::byte>>(mh_blobs, 2U))
          .is_ok()) {
    return fail_at(__LINE__, 83);
  }
  if (libtpu::Profiler::merge_multihost_xspace(
          1U, 50ULL, std::span<const uint32_t>(mh_hosts, 2U),
          std::span<const int64_t>(mh_good_offsets, 2U),
          std::span<const std::span<const std::byte>>(mh_blobs, 1U))
          .is_ok()) {
    return fail_at(__LINE__, 83);
  }
  if (libtpu::Profiler::merge_multihost_xspace(
          1U, 50ULL, std::span<const uint32_t>(mh_hosts, 2U),
          std::span<const int64_t>(mh_bad_offsets, 2U),
          std::span<const std::span<const std::byte>>(mh_blobs, 2U))
          .is_ok()) {
    return fail_at(__LINE__, 83);
  }
  auto mr_ok = libtpu::Profiler::merge_multihost_xspace(
      1U, 50ULL, std::span<const uint32_t>(mh_hosts, 2U),
      std::span<const int64_t>(mh_good_offsets, 2U),
      std::span<const std::span<const std::byte>>(mh_blobs, 2U));
  if (!mr_ok.is_ok() || mr_ok.value().empty()) {
    return fail_at(__LINE__, 83);
  }

  /* Phase 1 §4.1 C++20 `Status::silicon_error_kind()` bijection */
  struct SiliconCase {
    int32_t code;
    const char *msg;
    libtpu::SiliconErrorKind expected;
  };
  const SiliconCase sil_cases[9] = {
      {0, "", libtpu::SiliconErrorKind::None},
      {14, "VFIO container/group attach failed on device 0",
       libtpu::SiliconErrorKind::VfioContainerAttach},
      {14, "VFIO region map error on device 0",
       libtpu::SiliconErrorKind::VfioRegionMap},
      {14, "Physical HIB/PLL/GCSR bring-up error on device 0",
       libtpu::SiliconErrorKind::PhysicalHibBringUp},
      {14, "Physical HBM DMA engine error on device 0",
       libtpu::SiliconErrorKind::PhysicalHbmDmaEngine},
      {3, "DeepSea hardware ISA encode error for 'glc'",
       libtpu::SiliconErrorKind::DeepseaHardwareIsaEncode},
      {3, "Executable relocation segment error in 'CODE'",
       libtpu::SiliconErrorKind::ExecutableRelocationSegment},
      {13, "Hardware ASIC trap on device 0",
       libtpu::SiliconErrorKind::HardwareAsicTrap},
      {14, "Physical ICI optical fabric error on chip 0",
       libtpu::SiliconErrorKind::PhysicalIciFabric},
  };
  for (size_t i = 0; i < 9U; ++i) {
    libtpu::Status sil_st(LibTpuCStatus{sil_cases[i].code, nullptr},
                          sil_cases[i].msg);
    if (sil_st.silicon_error_kind() != sil_cases[i].expected) {
      return fail_at(__LINE__, 84);
    }
  }

  /* Phase 2 §5.1 C++20 `Client::execution_backend()` & C11 provenance query */
  libtpu::Client empty_exec_client;
  if (empty_exec_client.execution_backend() !=
      libtpu::ExecutionBackend::Unknown) {
    return fail_at(__LINE__, 85);
  }
  const libtpu::ExecutionBackend active_be = client.execution_backend();
  if (active_be != libtpu::ExecutionBackend::PhysicalTpuSilicon &&
      active_be != libtpu::ExecutionBackend::VirtualEmulator) {
    return fail_at(__LINE__, 86);
  }
  uint8_t c_prov = 0U;
  LibTpuCStatus prov_null_st =
      libtpu_rs_query_execution_backend(client.raw(), nullptr);
  if (prov_null_st.code == 0) {
    return fail_at(__LINE__, 87);
  }
  libtpu_rs_status_free(prov_null_st);
  LibTpuCStatus prov_global_st =
      libtpu_rs_query_execution_backend(nullptr, &c_prov);
  if (prov_global_st.code != 0 ||
      (c_prov != LIBTPU_EXECUTION_BACKEND_PHYSICAL_TPU_SILICON &&
       c_prov != LIBTPU_EXECUTION_BACKEND_VIRTUAL_EMULATOR)) {
    libtpu_rs_status_free(prov_global_st);
    return fail_at(__LINE__, 88);
  }
  libtpu_rs_status_free(prov_global_st);

  /* Phase 2 §5.2 C++20 `Client::pci_attachment()` &
   * `Client::compute_provenance()` */
  if (empty_exec_client.pci_attachment() !=
          libtpu::PciAttachment::OfflineUnattached ||
      empty_exec_client.compute_provenance() !=
          libtpu::ComputeProvenance::HostCpuSimdRuntime) {
    return fail_at(__LINE__, 188);
  }
  const libtpu::PciAttachment active_pci = client.pci_attachment();
  const libtpu::ComputeProvenance active_cp = client.compute_provenance(0U);
  if (static_cast<uint8_t>(active_pci) > 2U ||
      static_cast<uint8_t>(active_cp) > 3U) {
    return fail_at(__LINE__, 189);
  }
  LibTpuCStatus pci_null_st =
      libtpu_rs_query_pci_attachment(client.raw(), nullptr);
  if (pci_null_st.code == 0) {
    return fail_at(__LINE__, 190);
  }
  libtpu_rs_status_free(pci_null_st);
  uint8_t c_pci_att = 255U;
  LibTpuCStatus pci_glob_st =
      libtpu_rs_query_pci_attachment(nullptr, &c_pci_att);
  if (pci_glob_st.code != 0 ||
      c_pci_att > LIBTPU_PCI_ATTACHMENT_LINUX_GASKET_ACCEL) {
    libtpu_rs_status_free(pci_glob_st);
    return fail_at(__LINE__, 191);
  }
  libtpu_rs_status_free(pci_glob_st);
  LibTpuCStatus cp_null_st =
      libtpu_rs_query_compute_provenance(client.raw(), 0U, nullptr);
  if (cp_null_st.code == 0) {
    return fail_at(__LINE__, 192);
  }
  libtpu_rs_status_free(cp_null_st);
  uint8_t c_comp_prov = 255U;
  LibTpuCStatus cp_glob_st =
      libtpu_rs_query_compute_provenance(nullptr, 0U, &c_comp_prov);
  if (cp_glob_st.code != 0 ||
      c_comp_prov > LIBTPU_COMPUTE_PROVENANCE_PHYSICAL_ASIC_TENSOR_CORE) {
    libtpu_rs_status_free(cp_glob_st);
    return fail_at(__LINE__, 193);
  }
  libtpu_rs_status_free(cp_glob_st);

  /* Phase 9 §12.1 C++20 `query_hardware_sensor_telemetry` */
  auto sens_oob = libtpu::query_hardware_sensor_telemetry(99U);
  if (sens_oob.is_ok()) {
    return fail_at(__LINE__, 89);
  }
  auto sens_ok = libtpu::query_hardware_sensor_telemetry();
  if (!sens_ok.is_ok() || sens_ok.value().thermal_millicelsius == 0U ||
      sens_ok.value().power_milliwatts == 0U ||
      sens_ok.value().hbm_capacity_bytes == 0ULL) {
    return fail_at(__LINE__, 90);
  }

  /* Phase 2 §5.2 C++20 `Client::host_simd_capabilities()` &
   * `query_host_simd_capabilities()` */
  static_assert(sizeof(libtpu::HostSimdCapabilities) == 64,
                "HostSimdCapabilities == 64");
  auto null_simd_res = empty_exec_client.host_simd_capabilities();
  if (null_simd_res.is_ok()) {
    return fail_at(__LINE__, 91);
  }
  auto cli_simd_res = client.host_simd_capabilities();
  auto global_simd_res = libtpu::query_host_simd_capabilities();
  if (!cli_simd_res.is_ok() || !global_simd_res.is_ok() ||
      cli_simd_res.value().active_gemm_workers == 0U ||
      cli_simd_res.value().virtual_chip_count == 0U ||
      cli_simd_res.value().subteam_threads_per_chip == 0U ||
      global_simd_res.value().emulated_hbm_quota_bytes == 0ULL) {
    return fail_at(__LINE__, 92);
  }

  /* Phase 6 §9.3 C++20 `compile_to_wgsl_bundle_proto` */
  auto wgsl_bad = libtpu::compile_to_wgsl_bundle_proto("");
  if (wgsl_bad.is_ok()) {
    return fail_at(__LINE__, 93);
  }
  constexpr std::string_view kWgslMlir =
      "module @cpp_wgsl { func.func @main(%a: tensor<4xf32>, %b: tensor<4xf32>)"
      " -> tensor<4xf32> { %0 = stablehlo.multiply %a, %b : tensor<4xf32> "
      "return %0 : tensor<4xf32> } }";
  auto wgsl_ok = libtpu::compile_to_wgsl_bundle_proto(
      kWgslMlir, "mlir", libtpu::TpuVersion::V7x,
      libtpu::WgslLoweringMode::FusedKernels, 1U, 2U);
  if (!wgsl_ok.is_ok() || wgsl_ok.value().size() < 32U) {
    return fail_at(__LINE__, 94);
  }

  /* Phase 5 §8.2 C++20 0.0.55 StepwatchAttributedCause & StridedGatherSpec */
  if (libtpu::stepwatch_attributed_cause_name(
          libtpu::StepwatchAttributedCause::MxlaHostCompute) !=
          "MXLA_HOST_COMPUTE" ||
      libtpu::stepwatch_attributed_cause_name(
          static_cast<libtpu::StepwatchAttributedCause>(-5)) !=
          "STEPWATCH_CAUSE_UNSPECIFIED" ||
      libtpu::stepwatch_attributed_cause_name(
          static_cast<libtpu::StepwatchAttributedCause>(99)) !=
          "STEPWATCH_CAUSE_UNSPECIFIED") {
    return fail_at(__LINE__, 95);
  }
  const uint8_t cpp_sg_src[16] = {10U, 11U, 12U, 13U, 20U, 21U, 22U, 23U,
                                  30U, 31U, 32U, 33U, 40U, 41U, 42U, 43U};
  const size_t cpp_sg_cnt[2] = {2U, 2U};
  const ptrdiff_t cpp_sg_str[2] = {8, -4};
  const libtpu::StridedGatherSpec cpp_sg_ok{
      4U, std::span<const size_t>(cpp_sg_cnt, 2U), 4, 16U,
      std::span<const ptrdiff_t>(cpp_sg_str, 2U)};
  auto cpp_sg_res = libtpu::execute_strided_gather(
      cpp_sg_ok, std::span<const uint8_t>(cpp_sg_src, 16U));
  if (!cpp_sg_res.is_ok() || cpp_sg_res.value().size() != 16U ||
      cpp_sg_res.value()[0] != 20U || cpp_sg_res.value()[4] != 10U ||
      cpp_sg_res.value()[8] != 40U || cpp_sg_res.value()[12] != 30U) {
    return fail_at(__LINE__, 96);
  }
  const libtpu::StridedGatherSpec cpp_sg_mismatch{
      4U, std::span<const size_t>(cpp_sg_cnt, 2U), 0, 16U,
      std::span<const ptrdiff_t>(cpp_sg_str, 1U)};
  const libtpu::StridedGatherSpec cpp_sg_oob{
      4U, std::span<const size_t>(cpp_sg_cnt, 2U), 0, 32U,
      std::span<const ptrdiff_t>(cpp_sg_str, 2U)};
  const libtpu::StridedGatherSpec cpp_sg_scalar{
      4U, std::span<const size_t>(), 0, 4U, std::span<const ptrdiff_t>()};
  if (libtpu::execute_strided_gather(cpp_sg_mismatch,
                                     std::span<const uint8_t>(cpp_sg_src, 16U))
          .is_ok() ||
      libtpu::execute_strided_gather(cpp_sg_oob,
                                     std::span<const uint8_t>(cpp_sg_src, 16U))
          .is_ok() ||
      !libtpu::execute_strided_gather(cpp_sg_scalar,
                                      std::span<const uint8_t>(cpp_sg_src, 16U))
           .is_ok()) {
    return fail_at(__LINE__, 97);
  }

  return 0;
}
