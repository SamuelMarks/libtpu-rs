/**
 * @file test_libtpu_c11.c
 * @brief Strict C11 (`-std=c11 -Wall -Wextra -Wpedantic -Wconversion -Werror`)
 * ABI offset/size verification and runtime test suite for `libtpu.h`.
 */

#include "libtpu.h"
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

/** @cond INTERNAL */
/* Bit-exact C11 offset verification across all 138 PJRT_Api function slots. */
_Static_assert(offsetof(PJRT_Api, struct_size) == 0x000, "struct_size");
_Static_assert(offsetof(PJRT_Api, extension_start) == 0x008, "extension_start");
_Static_assert(offsetof(PJRT_Api, pjrt_api_version) == 0x010, "api_version");
_Static_assert(offsetof(PJRT_Api, pjrt_error_destroy) == 0x028, "slot 1");
_Static_assert(offsetof(PJRT_Api, pjrt_error_message) == 0x030, "slot 2");
_Static_assert(offsetof(PJRT_Api, pjrt_error_get_code) == 0x038, "slot 3");
_Static_assert(offsetof(PJRT_Api, pjrt_plugin_initialize) == 0x040, "slot 4");
_Static_assert(offsetof(PJRT_Api, pjrt_plugin_attributes) == 0x048, "slot 5");
_Static_assert(offsetof(PJRT_Api, pjrt_event_destroy) == 0x050, "slot 6");
_Static_assert(offsetof(PJRT_Api, pjrt_event_is_ready) == 0x058, "slot 7");
_Static_assert(offsetof(PJRT_Api, pjrt_event_error) == 0x060, "slot 8");
_Static_assert(offsetof(PJRT_Api, pjrt_event_await) == 0x068, "slot 9");
_Static_assert(offsetof(PJRT_Api, pjrt_event_on_ready) == 0x070, "slot 10");
_Static_assert(offsetof(PJRT_Api, pjrt_client_create) == 0x078, "slot 11");
_Static_assert(offsetof(PJRT_Api, pjrt_client_destroy) == 0x080, "slot 12");
_Static_assert(offsetof(PJRT_Api, pjrt_client_platform_name) == 0x088,
               "slot 13");
_Static_assert(offsetof(PJRT_Api, pjrt_client_process_index) == 0x090,
               "slot 14");
_Static_assert(offsetof(PJRT_Api, pjrt_client_platform_version) == 0x098,
               "slot 15");
_Static_assert(offsetof(PJRT_Api, pjrt_client_devices) == 0x0a0, "slot 16");
_Static_assert(offsetof(PJRT_Api, pjrt_client_addressable_devices) == 0x0a8,
               "slot 17");
_Static_assert(offsetof(PJRT_Api, pjrt_client_lookup_device) == 0x0b0,
               "slot 18");
_Static_assert(offsetof(PJRT_Api, pjrt_client_lookup_addressable_device) ==
                   0x0b8,
               "slot 19");
_Static_assert(offsetof(PJRT_Api, pjrt_client_addressable_memories) == 0x0c0,
               "slot 20");
_Static_assert(offsetof(PJRT_Api, pjrt_client_compile) == 0x0c8, "slot 21");
_Static_assert(offsetof(PJRT_Api, pjrt_client_default_device_assignment) ==
                   0x0d0,
               "slot 22");
_Static_assert(offsetof(PJRT_Api, pjrt_client_buffer_from_host_buffer) == 0x0d8,
               "slot 23");
_Static_assert(offsetof(PJRT_Api, pjrt_device_description_id) == 0x0e0,
               "slot 24");
_Static_assert(offsetof(PJRT_Api, pjrt_device_description_process_index) ==
                   0x0e8,
               "slot 25");
_Static_assert(offsetof(PJRT_Api, pjrt_device_description_attributes) == 0x0f0,
               "slot 26");
_Static_assert(offsetof(PJRT_Api, pjrt_device_description_kind) == 0x0f8,
               "slot 27");
_Static_assert(offsetof(PJRT_Api, pjrt_device_description_debug_string) ==
                   0x100,
               "slot 28");
_Static_assert(offsetof(PJRT_Api, pjrt_device_description_to_string) == 0x108,
               "slot 29");
_Static_assert(offsetof(PJRT_Api, pjrt_device_get_description) == 0x110,
               "slot 30");
_Static_assert(offsetof(PJRT_Api, pjrt_device_is_addressable) == 0x118,
               "slot 31");
_Static_assert(offsetof(PJRT_Api, pjrt_device_local_hardware_id) == 0x120,
               "slot 32");
_Static_assert(offsetof(PJRT_Api, pjrt_device_addressable_memories) == 0x128,
               "slot 33");
_Static_assert(offsetof(PJRT_Api, pjrt_device_default_memory) == 0x130,
               "slot 34");
_Static_assert(offsetof(PJRT_Api, pjrt_device_memory_stats) == 0x138,
               "slot 35");
_Static_assert(offsetof(PJRT_Api, pjrt_memory_id) == 0x140, "slot 36");
_Static_assert(offsetof(PJRT_Api, pjrt_memory_kind) == 0x148, "slot 37");
_Static_assert(offsetof(PJRT_Api, pjrt_memory_debug_string) == 0x150,
               "slot 38");
_Static_assert(offsetof(PJRT_Api, pjrt_memory_to_string) == 0x158, "slot 39");
_Static_assert(offsetof(PJRT_Api, pjrt_memory_addressable_by_devices) == 0x160,
               "slot 40");
_Static_assert(offsetof(PJRT_Api, pjrt_executable_destroy) == 0x168, "slot 41");
_Static_assert(offsetof(PJRT_Api, pjrt_executable_name) == 0x170, "slot 42");
_Static_assert(offsetof(PJRT_Api, pjrt_executable_num_replicas) == 0x178,
               "slot 43");
_Static_assert(offsetof(PJRT_Api, pjrt_executable_num_partitions) == 0x180,
               "slot 44");
_Static_assert(offsetof(PJRT_Api, pjrt_executable_num_outputs) == 0x188,
               "slot 45");
_Static_assert(offsetof(PJRT_Api,
                        pjrt_executable_size_of_generated_code_in_bytes) ==
                   0x190,
               "slot 46");
_Static_assert(offsetof(PJRT_Api, pjrt_executable_get_cost_analysis) == 0x198,
               "slot 47");
_Static_assert(offsetof(PJRT_Api, pjrt_executable_output_memory_kinds) == 0x1a0,
               "slot 48");
_Static_assert(offsetof(PJRT_Api, pjrt_executable_optimized_program) == 0x1a8,
               "slot 49");
_Static_assert(offsetof(PJRT_Api, pjrt_executable_serialize) == 0x1b0,
               "slot 50");
_Static_assert(offsetof(PJRT_Api, pjrt_loaded_executable_destroy) == 0x1b8,
               "slot 51");
_Static_assert(offsetof(PJRT_Api, pjrt_loaded_executable_get_executable) ==
                   0x1c0,
               "slot 52");
_Static_assert(offsetof(PJRT_Api, pjrt_loaded_executable_addressable_devices) ==
                   0x1c8,
               "slot 53");
_Static_assert(offsetof(PJRT_Api, pjrt_loaded_executable_delete) == 0x1d0,
               "slot 54");
_Static_assert(offsetof(PJRT_Api, pjrt_loaded_executable_is_deleted) == 0x1d8,
               "slot 55");
_Static_assert(offsetof(PJRT_Api, pjrt_loaded_executable_execute) == 0x1e0,
               "slot 56");
_Static_assert(offsetof(PJRT_Api, pjrt_executable_deserialize_and_load) ==
                   0x1e8,
               "slot 57");
_Static_assert(offsetof(PJRT_Api, pjrt_loaded_executable_fingerprint) == 0x1f0,
               "slot 58");
_Static_assert(offsetof(PJRT_Api, pjrt_buffer_destroy) == 0x1f8, "slot 59");
_Static_assert(offsetof(PJRT_Api, pjrt_buffer_element_type) == 0x200,
               "slot 60");
_Static_assert(offsetof(PJRT_Api, pjrt_buffer_dimensions) == 0x208, "slot 61");
_Static_assert(offsetof(PJRT_Api, pjrt_buffer_unpadded_dimensions) == 0x210,
               "slot 62");
_Static_assert(offsetof(PJRT_Api, pjrt_buffer_dynamic_dimension_indices) ==
                   0x218,
               "slot 63");
_Static_assert(offsetof(PJRT_Api, pjrt_buffer_get_memory_layout) == 0x220,
               "slot 64");
_Static_assert(offsetof(PJRT_Api, pjrt_buffer_on_device_size_in_bytes) == 0x228,
               "slot 65");
_Static_assert(offsetof(PJRT_Api, pjrt_buffer_device) == 0x230, "slot 66");
_Static_assert(offsetof(PJRT_Api, pjrt_buffer_memory) == 0x238, "slot 67");
_Static_assert(offsetof(PJRT_Api, pjrt_buffer_delete) == 0x240, "slot 68");
_Static_assert(offsetof(PJRT_Api, pjrt_buffer_is_deleted) == 0x248, "slot 69");
_Static_assert(offsetof(PJRT_Api, pjrt_buffer_copy_to_device) == 0x250,
               "slot 70");
_Static_assert(offsetof(PJRT_Api, pjrt_buffer_to_host_buffer) == 0x258,
               "slot 71");
_Static_assert(offsetof(PJRT_Api, pjrt_buffer_is_on_cpu) == 0x260, "slot 72");
_Static_assert(offsetof(PJRT_Api, pjrt_buffer_ready_event) == 0x268, "slot 73");
_Static_assert(offsetof(PJRT_Api, pjrt_buffer_unsafe_pointer) == 0x270,
               "slot 74");
_Static_assert(offsetof(PJRT_Api,
                        pjrt_buffer_increase_external_reference_count) == 0x278,
               "slot 75");
_Static_assert(offsetof(PJRT_Api,
                        pjrt_buffer_decrease_external_reference_count) == 0x280,
               "slot 76");
_Static_assert(offsetof(PJRT_Api,
                        pjrt_buffer_opaque_device_memory_data_pointer) == 0x288,
               "slot 77");
_Static_assert(offsetof(PJRT_Api, pjrt_copy_to_device_stream_destroy) == 0x290,
               "slot 78");
_Static_assert(offsetof(PJRT_Api, pjrt_copy_to_device_stream_add_chunk) ==
                   0x298,
               "slot 79");
_Static_assert(offsetof(PJRT_Api, pjrt_copy_to_device_stream_total_bytes) ==
                   0x2a0,
               "slot 80");
_Static_assert(offsetof(PJRT_Api, pjrt_copy_to_device_stream_granule_size) ==
                   0x2a8,
               "slot 81");
_Static_assert(offsetof(PJRT_Api, pjrt_copy_to_device_stream_current_bytes) ==
                   0x2b0,
               "slot 82");
_Static_assert(offsetof(PJRT_Api, pjrt_topology_description_create) == 0x2b8,
               "slot 83");
_Static_assert(offsetof(PJRT_Api, pjrt_topology_description_destroy) == 0x2c0,
               "slot 84");
_Static_assert(offsetof(PJRT_Api, pjrt_topology_description_platform_name) ==
                   0x2c8,
               "slot 85");
_Static_assert(offsetof(PJRT_Api, pjrt_topology_description_platform_version) ==
                   0x2d0,
               "slot 86");
_Static_assert(offsetof(PJRT_Api,
                        pjrt_topology_description_get_device_descriptions) ==
                   0x2d8,
               "slot 87");
_Static_assert(offsetof(PJRT_Api, pjrt_topology_description_serialize) == 0x2e0,
               "slot 88");
_Static_assert(offsetof(PJRT_Api, pjrt_topology_description_attributes) ==
                   0x2e8,
               "slot 89");
_Static_assert(offsetof(PJRT_Api, pjrt_compile) == 0x2f0, "slot 90");
_Static_assert(offsetof(PJRT_Api, pjrt_executable_output_element_types) ==
                   0x2f8,
               "slot 91");
_Static_assert(offsetof(PJRT_Api, pjrt_executable_output_dimensions) == 0x300,
               "slot 92");
_Static_assert(offsetof(PJRT_Api, pjrt_buffer_copy_to_memory) == 0x308,
               "slot 93");
_Static_assert(offsetof(PJRT_Api, pjrt_client_create_view_of_device_buffer) ==
                   0x310,
               "slot 94");
_Static_assert(offsetof(PJRT_Api, pjrt_executable_fingerprint) == 0x318,
               "slot 95");
_Static_assert(offsetof(PJRT_Api, pjrt_client_topology_description) == 0x320,
               "slot 96");
_Static_assert(offsetof(PJRT_Api, pjrt_executable_get_compiled_memory_stats) ==
                   0x328,
               "slot 97");
_Static_assert(offsetof(PJRT_Api, pjrt_memory_kind_id) == 0x330, "slot 98");
_Static_assert(offsetof(PJRT_Api, pjrt_execute_context_create) == 0x338,
               "slot 99");
_Static_assert(offsetof(PJRT_Api, pjrt_execute_context_destroy) == 0x340,
               "slot 100");
_Static_assert(offsetof(PJRT_Api, pjrt_buffer_copy_raw_to_host) == 0x348,
               "slot 101");
_Static_assert(offsetof(PJRT_Api, pjrt_async_transfer_manager_destroy) == 0x350,
               "slot 102");
_Static_assert(offsetof(PJRT_Api, pjrt_async_transfer_manager_transfer_data) ==
                   0x358,
               "slot 103");
_Static_assert(offsetof(PJRT_Api,
                        pjrt_client_create_buffers_for_async_host_to_device) ==
                   0x360,
               "slot 104");
_Static_assert(offsetof(PJRT_Api,
                        pjrt_async_transfer_manager_retrieve_buffer) == 0x368,
               "slot 105");
_Static_assert(offsetof(PJRT_Api, pjrt_async_transfer_manager_device) == 0x370,
               "slot 106");
_Static_assert(offsetof(PJRT_Api, pjrt_async_transfer_manager_buffer_count) ==
                   0x378,
               "slot 107");
_Static_assert(offsetof(PJRT_Api, pjrt_async_transfer_manager_buffer_size) ==
                   0x380,
               "slot 108");
_Static_assert(offsetof(PJRT_Api,
                        pjrt_async_transfer_manager_set_buffer_error) == 0x388,
               "slot 109");
_Static_assert(offsetof(PJRT_Api, pjrt_async_transfer_manager_add_metadata) ==
                   0x390,
               "slot 110");
_Static_assert(offsetof(PJRT_Api, pjrt_client_dma_map) == 0x398, "slot 111");
_Static_assert(offsetof(PJRT_Api, pjrt_client_dma_unmap) == 0x3a0, "slot 112");
_Static_assert(offsetof(PJRT_Api, pjrt_client_create_uninitialized_buffer) ==
                   0x3a8,
               "slot 113");
_Static_assert(offsetof(PJRT_Api, pjrt_client_update_global_process_info) ==
                   0x3b0,
               "slot 114");
_Static_assert(offsetof(PJRT_Api, pjrt_topology_description_deserialize) ==
                   0x3b8,
               "slot 115");
_Static_assert(offsetof(PJRT_Api, pjrt_client_create_alias_buffer) == 0x3c0,
               "slot 116");
_Static_assert(offsetof(PJRT_Api, pjrt_client_fulfill_alias_buffer) == 0x3c8,
               "slot 117");
_Static_assert(offsetof(PJRT_Api,
                        pjrt_loaded_executable_get_device_assignment) == 0x3d0,
               "slot 118");
_Static_assert(offsetof(PJRT_Api, pjrt_client_create_error_buffer) == 0x3d8,
               "slot 119");
_Static_assert(offsetof(PJRT_Api,
                        pjrt_async_transfer_manager_transfer_literal) == 0x3e0,
               "slot 120");
_Static_assert(offsetof(PJRT_Api, pjrt_buffer_copy_raw_to_host_future) == 0x3e8,
               "slot 121");
_Static_assert(offsetof(PJRT_Api, pjrt_device_poison_execution) == 0x3f0,
               "slot 122");
_Static_assert(offsetof(PJRT_Api, pjrt_device_create_async_tracking_event) ==
                   0x3f8,
               "slot 123");
_Static_assert(offsetof(PJRT_Api, pjrt_async_tracking_event_destroy) == 0x400,
               "slot 124");
_Static_assert(offsetof(PJRT_Api, pjrt_executable_get_compile_options) == 0x408,
               "slot 125");
_Static_assert(offsetof(PJRT_Api, pjrt_buffer_donate_with_control_dependency) ==
                   0x410,
               "slot 126");
_Static_assert(offsetof(PJRT_Api, pjrt_event_create) == 0x418, "slot 127");
_Static_assert(offsetof(PJRT_Api, pjrt_event_set) == 0x420, "slot 128");
_Static_assert(offsetof(PJRT_Api, pjrt_device_get_attributes) == 0x428,
               "slot 129");
_Static_assert(offsetof(PJRT_Api, pjrt_client_load) == 0x430, "slot 130");
_Static_assert(
    offsetof(PJRT_Api, pjrt_loaded_executable_addressable_device_logical_ids) ==
        0x438,
    "slot 131");
_Static_assert(offsetof(PJRT_Api, pjrt_buffer_bitcast) == 0x440, "slot 132");
_Static_assert(offsetof(PJRT_Api, pjrt_error_for_each_payload) == 0x448,
               "slot 133");
_Static_assert(offsetof(PJRT_Api, pjrt_topology_description_fingerprint) ==
                   0x450,
               "slot 134");
_Static_assert(offsetof(PJRT_Api, pjrt_executable_parameter_memory_kinds) ==
                   0x458,
               "slot 135");
_Static_assert(offsetof(PJRT_Api, pjrt_device_clear_memory_stats) == 0x460,
               "slot 136");
_Static_assert(
    offsetof(PJRT_Api,
             pjrt_topology_description_make_canonical_shape_for_memory_space) ==
        0x468,
    "slot 137");
_Static_assert(offsetof(PJRT_Api,
                        pjrt_topology_description_get_memory_space_kind_ids) ==
                   0x470,
               "slot 138");
_Static_assert(offsetof(PJRT_Client_BufferFromHostBuffer_Args, device) == 0x50,
               "H2D.device == 0x50");
_Static_assert(offsetof(PJRT_Client_BufferFromHostBuffer_Args, memory) == 0x58,
               "H2D.memory == 0x58");
_Static_assert(offsetof(PJRT_Client_BufferFromHostBuffer_Args, device_layout) ==
                   0x60,
               "H2D.device_layout == 0x60");
_Static_assert(offsetof(PJRT_Client_BufferFromHostBuffer_Args,
                        done_with_host_buffer) == 0x68,
               "H2D.done_with_host_buffer == 0x68");
_Static_assert(offsetof(PJRT_Client_BufferFromHostBuffer_Args, buffer) == 0x70,
               "H2D.buffer == 0x70");
/** @endcond */

/**
 * @brief Entry point executing C11 vtable, extension chain, and end-to-end
 * compile/execute verification against `libtpu.h`.
 * @return `0` on full ABI and behavioral parity, non-zero on failure.
 */
int main(void) {
  const PJRT_Api *api = GetPjrtApi();
  if (api == NULL || api->struct_size != 1144U ||
      api->pjrt_api_version.minor_version != LIBTPU_PJRT_API_MINOR ||
      LIBTPU_PJRT_API_MINOR != 120 || LIBTPU_RUNTIME_BASE_ABI_VERSION != 168 ||
      LIBTPU_VERSION_PATCH != 55 ||
      strcmp(LIBTPU_VERSION_STRING, "0.0.55") != 0 ||
      strcmp(libtpu_rs_version(), "0.0.55") != 0 ||
      strcmp(TpuDriver_Version(), "0.0.55") != 0) {
    return 1;
  }

  /* Verify exact 18-node 0.0.54 TPU PJRT extension chain order, IDs, & sizes.
   */
  const int32_t expected_types[18] = {5,  24, 23, 22, 21, 20, 19, 18, 17,
                                      16, 14, 9,  12, 13, 6,  4,  8,  1};
  const size_t expected_sizes[18] = {48U, 56U,  32U, 64U,  96U, 120U,
                                     40U, 288U, 96U, 280U, 40U, 192U,
                                     56U, 40U,  40U, 80U,  80U, 40U};
  const PJRT_Extension_Base *cur = api->extension_start;
  for (size_t i = 0U; i < 18U; ++i) {
    if (cur == NULL || cur->ext_type != expected_types[i] ||
        cur->struct_size != expected_sizes[i]) {
      return 2;
    }
    cur = cur->next;
  }
  if (cur != NULL) {
    return 3;
  }

  const PJRT_FFI_Extension *ffi_ext = PJRT_FFI_GetExtension();
  const LibtpuSdk_Api *sdk = GetLibtpuSdkApi();
  if (ffi_ext == NULL || ffi_ext->base.ext_type != 5 ||
      ffi_ext->base.struct_size != 48U || sdk == NULL ||
      sdk->version_header != 0x0000000100000000ULL) {
    return 4;
  }

  /* Create PJRT_Client, exercise PJRT_XlaTransform_*, compile, and test ABI
   * compatibility. */
  PJRT_Client_Create_Args create_args;
  memset(&create_args, 0, sizeof(create_args));
  create_args.struct_size = sizeof(create_args);
  if (api->pjrt_client_create(&create_args) != NULL ||
      create_args.client == NULL) {
    return 5;
  }

  PJRT_XlaTransform_Register_Args xt_reg = {
      sizeof(PJRT_XlaTransform_Register_Args), NULL, "c11_test_pass", 13U, 77U};
  if (PJRT_XlaTransform_Register(&xt_reg) != NULL) {
    return 51;
  }
  PJRT_XlaTransform_List_Args xt_list = {sizeof(PJRT_XlaTransform_List_Args),
                                         NULL, NULL, 0U, NULL};
  if (PJRT_XlaTransform_List(&xt_list) != NULL || xt_list.num_names_out < 1U ||
      xt_list.names_out == NULL || xt_list.name_sizes_out == NULL) {
    return 52;
  }

  const char mlir_src[] =
      "module @c11 { func.func @main(%a: tensor<4xf32>, %b: tensor<4xf32>) -> "
      "tensor<4xf32> { %0 = stablehlo.add %a, %b : tensor<4xf32> return %0 : "
      "tensor<4xf32> } }";
  PJRT_Program prog;
  memset(&prog, 0, sizeof(prog));
  prog.struct_size = sizeof(prog);
  prog.code = (const char *)(uintptr_t)mlir_src;
  prog.code_size = sizeof(mlir_src) - 1U;
  prog.format = "mlir";
  prog.format_size = 4U;

  PJRT_Client_Compile_Args comp_args;
  memset(&comp_args, 0, sizeof(comp_args));
  comp_args.struct_size = sizeof(comp_args);
  comp_args.client = create_args.client;
  comp_args.program = &prog;
  if (api->pjrt_client_compile(&comp_args) != NULL ||
      comp_args.executable == NULL) {
    return 6;
  }

  PJRT_XlaTransform_Unregister_Args xt_unreg = {
      sizeof(PJRT_XlaTransform_Unregister_Args), NULL, "c11_test_pass", 13U};
  if (PJRT_XlaTransform_Unregister(&xt_unreg) != NULL) {
    return 53;
  }

  /* PJRT_AbiVersion_IsCompatible: Runtime <-> Runtime and Runtime <->
   * Executable */
  PJRT_LoadedExecutable_GetExecutable_Args get_ex = {
      sizeof(PJRT_LoadedExecutable_GetExecutable_Args), NULL,
      comp_args.executable, NULL};
  if (api->pjrt_loaded_executable_get_executable(&get_ex) != NULL ||
      get_ex.executable == NULL) {
    return 54;
  }
  PJRT_AbiVersion_Get_Args rt_abi_args = {sizeof(PJRT_AbiVersion_Get_Args),
                                          NULL, create_args.client, NULL};
  PJRT_AbiVersion_Get_Args ex_abi_args = {sizeof(PJRT_AbiVersion_Get_Args),
                                          NULL, get_ex.executable, NULL};
  if (PJRT_AbiVersion_ClientRuntime(&rt_abi_args) != NULL ||
      PJRT_AbiVersion_ExecutableGet(&ex_abi_args) != NULL ||
      rt_abi_args.abi_version_out == NULL ||
      ex_abi_args.abi_version_out == NULL) {
    return 55;
  }
  PJRT_AbiVersion_IsCompatible_Args abi_cmp = {
      sizeof(PJRT_AbiVersion_IsCompatible_Args), NULL,
      rt_abi_args.abi_version_out, ex_abi_args.abi_version_out, 0U};
  if (PJRT_AbiVersion_RuntimeCompatibleWithExecutable(&abi_cmp) != NULL ||
      abi_cmp.is_compatible_out != 1U) {
    return 56;
  }
  abi_cmp.other_abi_version = rt_abi_args.abi_version_out;
  abi_cmp.is_compatible_out = 0U;
  if (PJRT_AbiVersion_RuntimeCompatibleWithRuntime(&abi_cmp) != NULL ||
      abi_cmp.is_compatible_out != 1U) {
    return 57;
  }
  PJRT_AbiVersion_Destroy_Args rt_abi_del = {
      sizeof(PJRT_AbiVersion_Destroy_Args), NULL, rt_abi_args.abi_version_out};
  PJRT_AbiVersion_Destroy_Args ex_abi_del = {
      sizeof(PJRT_AbiVersion_Destroy_Args), NULL, ex_abi_args.abi_version_out};
  if (PJRT_AbiVersion_RuntimeDestroy(&rt_abi_del) != NULL ||
      PJRT_AbiVersion_ExecutableDestroy(&ex_abi_del) != NULL) {
    return 58;
  }
  PJRT_Executable_Destroy_Args raw_ex_del = {
      sizeof(PJRT_Executable_Destroy_Args), NULL, get_ex.executable};
  if (api->pjrt_executable_destroy(&raw_ex_del) != NULL) {
    return 59;
  }

  /* PJRT_RawBuffer_* lifecycle, offset H2D/D2H, and out-of-bounds error
   * contracts */
  PJRT_Client_Devices_Args devs_args = {sizeof(PJRT_Client_Devices_Args), NULL,
                                        create_args.client, NULL, 0U};
  if (api->pjrt_client_addressable_devices(&devs_args) != NULL ||
      devs_args.num_devices == 0U) {
    return 60;
  }
  const float init_vals[4] = {1.0F, 2.0F, 3.0F, 4.0F};
  const int64_t rb_dims[1] = {4};
  PJRT_Client_BufferFromHostBuffer_Args h2d = {
      sizeof(PJRT_Client_BufferFromHostBuffer_Args),
      NULL,
      create_args.client,
      init_vals,
      11,
      0,
      rb_dims,
      1U,
      NULL,
      0U,
      0,
      0,
      devs_args.devices[0],
      NULL,
      NULL,
      NULL,
      NULL};
  if (api->pjrt_client_buffer_from_host_buffer(&h2d) != NULL ||
      h2d.buffer == NULL) {
    return 61;
  }
  PJRT_Event_Destroy_Args ev_del = {sizeof(PJRT_Event_Destroy_Args), NULL,
                                    h2d.done_with_host_buffer};
  (void)api->pjrt_event_destroy(&ev_del);

  PJRT_RawBuffer_Create_Args rb_create = {sizeof(PJRT_RawBuffer_Create_Args),
                                          NULL, h2d.buffer, NULL};
  if (PJRT_RawBuffer_CreateRawAliasOfBuffer(&rb_create) != NULL ||
      rb_create.raw_buffer_out == NULL) {
    return 62;
  }
  PJRT_RawBuffer_GetHostPointer_Args rb_ptr = {
      sizeof(PJRT_RawBuffer_GetHostPointer_Args), NULL,
      rb_create.raw_buffer_out, NULL};
  PJRT_RawBuffer_GetOnDeviceSizeInBytes_Args rb_sz = {
      sizeof(PJRT_RawBuffer_GetOnDeviceSizeInBytes_Args), NULL,
      rb_create.raw_buffer_out, 0U};
  PJRT_RawBuffer_GetMemorySpace_Args rb_mem = {
      sizeof(PJRT_RawBuffer_GetMemorySpace_Args), NULL,
      rb_create.raw_buffer_out, NULL};
  if (PJRT_RawBuffer_GetHostPointer(&rb_ptr) != NULL ||
      rb_ptr.host_pointer_out == NULL ||
      PJRT_RawBuffer_GetOnDeviceSizeInBytes(&rb_sz) != NULL ||
      rb_sz.on_device_size_in_bytes != 256U ||
      PJRT_RawBuffer_GetMemorySpace(&rb_mem) != NULL ||
      rb_mem.memory_space_out == NULL) {
    return 63;
  }
  const float patch_vals[2] = {99.0F, 100.0F};
  PJRT_RawBuffer_CopyRaw_Args rb_h2d = {sizeof(PJRT_RawBuffer_CopyRaw_Args),
                                        NULL,
                                        rb_create.raw_buffer_out,
                                        (void *)(uintptr_t)patch_vals,
                                        4,
                                        8,
                                        NULL};
  if (PJRT_RawBuffer_CopyRawHostToDevice(&rb_h2d) != NULL) {
    return 64;
  }
  ev_del.event = rb_h2d.event;
  (void)api->pjrt_event_destroy(&ev_del);

  float readback[4] = {0.0F, 0.0F, 0.0F, 0.0F};
  PJRT_RawBuffer_CopyRaw_Args rb_d2h = {sizeof(PJRT_RawBuffer_CopyRaw_Args),
                                        NULL,
                                        rb_create.raw_buffer_out,
                                        readback,
                                        0,
                                        16,
                                        NULL};
  if (PJRT_RawBuffer_CopyRawDeviceToHost(&rb_d2h) != NULL ||
      readback[0] != 1.0F || readback[1] != 99.0F || readback[2] != 100.0F ||
      readback[3] != 4.0F) {
    return 65;
  }
  ev_del.event = rb_d2h.event;
  (void)api->pjrt_event_destroy(&ev_del);

  /* Out-of-bounds offset + transfer_size must return PJRT_Error* */
  PJRT_RawBuffer_CopyRaw_Args rb_oob = {sizeof(PJRT_RawBuffer_CopyRaw_Args),
                                        NULL,
                                        rb_create.raw_buffer_out,
                                        readback,
                                        252,
                                        8,
                                        NULL};
  PJRT_Error *oob_err = PJRT_RawBuffer_CopyRawDeviceToHost(&rb_oob);
  if (oob_err == NULL) {
    return 66;
  }
  PJRT_Error_Destroy_Args oob_del = {sizeof(PJRT_Error_Destroy_Args), NULL,
                                     oob_err};
  api->pjrt_error_destroy(&oob_del);

  PJRT_RawBuffer_Destroy_Args rb_del = {sizeof(PJRT_RawBuffer_Destroy_Args),
                                        NULL, rb_create.raw_buffer_out};
  if (PJRT_RawBuffer_Destroy(&rb_del) != NULL) {
    return 67;
  }
  PJRT_Buffer_Destroy_Args b_del = {sizeof(PJRT_Buffer_Destroy_Args), NULL,
                                    h2d.buffer};
  if (api->pjrt_buffer_destroy(&b_del) != NULL) {
    return 68;
  }

  /* PJRT_MultiSlice_Config_* lifecycle */
  PJRT_Megascale_CreateDefaultConfig_Args msc_cr = {
      sizeof(PJRT_Megascale_CreateDefaultConfig_Args), NULL, NULL, NULL};
  if (PJRT_Megascale_CreateDefaultConfig(&msc_cr) != NULL ||
      msc_cr.config_out == NULL) {
    return 69;
  }
  PJRT_MultiSlice_Config_NumSlices_Args msc_ns = {
      sizeof(PJRT_MultiSlice_Config_NumSlices_Args), NULL, msc_cr.config_out,
      0U};
  PJRT_MultiSlice_Config_NumDevicesPerSlice_Args msc_nd = {
      sizeof(PJRT_MultiSlice_Config_NumDevicesPerSlice_Args), NULL,
      msc_cr.config_out, 0U, 0U};
  PJRT_MultiSlice_Config_SliceId_Args msc_sid = {
      sizeof(PJRT_MultiSlice_Config_SliceId_Args), NULL, msc_cr.config_out,
      99U};
  PJRT_MultiSlice_Config_Serialize_Args msc_ser = {
      sizeof(PJRT_MultiSlice_Config_Serialize_Args),
      NULL,
      msc_cr.config_out,
      NULL,
      0U,
      NULL};
  if (PJRT_MultiSlice_Config_NumSlices(&msc_ns) != NULL ||
      msc_ns.num_slices < 1U ||
      PJRT_MultiSlice_Config_NumDevicesPerSlice(&msc_nd) != NULL ||
      msc_nd.num_devices_per_slice_map < 1U ||
      PJRT_MultiSlice_Config_SliceId(&msc_sid) != NULL ||
      PJRT_MultiSlice_Config_Serialize(&msc_ser) != NULL ||
      msc_ser.serialized_bytes_size == 0U) {
    return 70;
  }
  PJRT_Metadata_Destroy_Args msc_ser_del = {sizeof(PJRT_Metadata_Destroy_Args),
                                            NULL, msc_ser.serialized_config};
  (void)PJRT_ExecutableMetadata_Destroy(&msc_ser_del);
  PJRT_MultiSlice_Config_Destroy_Args msc_del = {
      sizeof(PJRT_MultiSlice_Config_Destroy_Args), NULL, msc_cr.config_out};
  if (PJRT_MultiSlice_Config_Destroy(&msc_del) != NULL) {
    return 71;
  }

  /* TpuEmbeddingEngine_ConfigureMemory + CollateMemory with 0x00/0xFF binary
   * bytes */
  const uint8_t bin_cfg_in[6] = {0x00U, 0xFFU, 0x10U, 0x00U, 0xFEU, 0x01U};
  size_t mem0_sz = 0U;
  char *mem0_ptr = NULL;
  TpuStatus *emb_st = TpuStatus_New();
  TpuEmbeddingEngine_ConfigureMemory_Params cfg_mem = {
      sizeof(TpuEmbeddingEngine_ConfigureMemory_Params),
      NULL,
      2,
      0,
      (const char *)bin_cfg_in,
      sizeof(bin_cfg_in),
      &mem0_sz,
      &mem0_ptr,
      emb_st};
  if (TpuEmbeddingEngine_ConfigureMemory(&cfg_mem) != 0 ||
      !TpuStatus_Ok(emb_st) || mem0_ptr == NULL || mem0_sz == 0U) {
    return 72;
  }
  TpuSerializedProto task_slices[2] = {
      {mem0_ptr, mem0_sz},
      {mem0_ptr, mem0_sz},
  };
  size_t merged_sz = 0U;
  char *merged_ptr = NULL;
  TpuEmbeddingEngine_CollateMemory_Params col_mem = {
      sizeof(TpuEmbeddingEngine_CollateMemory_Params),
      NULL,
      2U,
      task_slices,
      &merged_sz,
      &merged_ptr,
      emb_st};
  if (TpuEmbeddingEngine_CollateMemory(&col_mem) != 0 ||
      !TpuStatus_Ok(emb_st) || merged_ptr == NULL || merged_sz == 0U) {
    return 73;
  }
  TpuConfigurationApi_FreeCharArray(mem0_ptr);
  TpuConfigurationApi_FreeCharArray(merged_ptr);
  TpuStatus_Free(emb_st);

  PJRT_LoadedExecutable_Destroy_Args del_exec;
  memset(&del_exec, 0, sizeof(del_exec));
  del_exec.struct_size = sizeof(del_exec);
  del_exec.executable = comp_args.executable;
  if (api->pjrt_loaded_executable_destroy(&del_exec) != NULL) {
    return 7;
  }

  PJRT_Client_Destroy_Args del_cli;
  memset(&del_cli, 0, sizeof(del_cli));
  del_cli.struct_size = sizeof(del_cli);
  del_cli.client = create_args.client;
  if (api->pjrt_client_destroy(&del_cli) != NULL) {
    return 8;
  }

  /* TpuDriver: GetCompiledProgramShape + FreeCompiledProgramShape +
   * Load/UnloadProgram (no double-free) */
  TpuDriver *drv = TpuDriver_Open("local://0");
  if (drv == NULL) {
    return 9;
  }
  TpuCompiledProgramHandle *cprog =
      TpuDriver_CompileProgramFromText(drv, mlir_src, 1, 0, NULL);
  TpuCompiledProgramShape *cshape =
      TpuDriver_GetCompiledProgramShape(drv, cprog);
  TpuLoadedProgramHandle *lprog = TpuDriver_LoadProgram(drv, 0, cprog, 0, NULL);
  if (cprog == NULL || cshape == NULL || lprog == NULL) {
    return 91;
  }
  TpuDriver_FreeCompiledProgramShape(cshape);
  TpuEvent *unld_ev = TpuDriver_UnloadProgram(drv, lprog, 0, NULL);
  TpuDriver_FreeEvent(unld_ev);
  TpuDriver_FreeCompiledProgramHandle(cprog);
  TpuStatus *rst_st = TpuDriver_Reset(drv);
  TpuStatus_Free(rst_st);
  TpuDriver_Close(drv);

  PJRT_Client_Create_Args doc_create_args = {
      sizeof(PJRT_Client_Create_Args),
      NULL,
      NULL,
      0,
      NULL,
      NULL,
      NULL,
      NULL,
      NULL,
      NULL,
      NULL,
  };
  if (api->pjrt_client_create(&doc_create_args) != NULL) {
    return 10;
  }
  PJRT_Client_Destroy_Args doc_destroy_args = {
      sizeof(PJRT_Client_Destroy_Args),
      NULL,
      doc_create_args.client,
  };
  if (api->pjrt_client_destroy(&doc_destroy_args) != NULL) {
    return 11;
  }

  PJRT_Triton_FreeAsm(NULL, 0U);

  /* Phase 5 C11 telemetry snapshot & autotune level controls */
  LibTpuCStatus null_p5 = libtpu_rs_query_phase5_telemetry(NULL);
  if (null_p5.code == 0) {
    return 12;
  }
  libtpu_rs_status_free(null_p5);
  LibTpuPhase5Telemetry p5;
  memset(&p5, 0, sizeof(p5));
  LibTpuCStatus ok_p5 = libtpu_rs_query_phase5_telemetry(&p5);
  if (ok_p5.code != 0) {
    return 13;
  }
  LibTpuCStatus bad_at = libtpu_rs_set_autotune_level(99U);
  if (bad_at.code == 0) {
    return 14;
  }
  libtpu_rs_status_free(bad_at);
  if (libtpu_rs_set_autotune_level(1U).code != 0 ||
      libtpu_rs_get_autotune_level() != 1U ||
      libtpu_rs_set_autotune_level(0U).code != 0 ||
      libtpu_rs_get_autotune_level() != 0U) {
    return 15;
  }

  /* 0.0.54 MegascaleErrorDigestEvent C11 wire build & inspection */
  uint8_t digest_wire[512];
  size_t digest_len = 0U;
  if (libtpu_rs_build_megascale_error_digest_test_event(
          false, digest_wire, sizeof(digest_wire), &digest_len)
              .code != 0 ||
      digest_len == 0U) {
    return 16;
  }
  LibTpuMegascaleErrorDigestSummary digest_sum;
  memset(&digest_sum, 0, sizeof(digest_sum));
  if (libtpu_rs_inspect_megascale_error_digest(1, digest_wire, digest_len,
                                               &digest_sum)
              .code != 0 ||
      digest_sum.culprit_worker_count != 1U ||
      digest_sum.faulty_link_count != 1U ||
      digest_sum.worker_error_count != 1U) {
    return 17;
  }

  /* Graduation telemetry & zero-copy buffer donation C11 verification */
  LibTpuCStatus null_grad = libtpu_rs_query_graduation_telemetry(NULL);
  if (null_grad.code == 0 || !libtpu_rs_buffer_is_deleted(NULL)) {
    return 18;
  }
  libtpu_rs_status_free(null_grad);
  LibTpuGraduationTelemetry grad_snap;
  memset(&grad_snap, 0, sizeof(grad_snap));
  if (libtpu_rs_query_graduation_telemetry(&grad_snap).code != 0 ||
      grad_snap.numa_gemm_workers < 1U) {
    return 19;
  }
  LibTpuCStatus null_frontier =
      libtpu_rs_query_silicon_frontier_telemetry(NULL);
  if (null_frontier.code == 0) {
    return 19;
  }
  libtpu_rs_status_free(null_frontier);
  LibTpuSiliconFrontierTelemetry frontier_snap;
  memset(&frontier_snap, 0, sizeof(frontier_snap));
  if (libtpu_rs_query_silicon_frontier_telemetry(&frontier_snap).code != 0 ||
      frontier_snap.unelided_execution_mode > 1U) {
    return 19;
  }
  LibTpuCStatus null_pmu = libtpu_rs_get_pmu_telemetry_snapshot(0U, NULL);
  if (null_pmu.code == 0) {
    return 19;
  }
  libtpu_rs_status_free(null_pmu);
  LibTpuPmuTelemetrySnapshot pmu_snap;
  memset(&pmu_snap, 0, sizeof(pmu_snap));
  LibTpuCStatus bad_dev_pmu =
      libtpu_rs_get_pmu_telemetry_snapshot(99U, &pmu_snap);
  if (bad_dev_pmu.code == 0) {
    return 19;
  }
  libtpu_rs_status_free(bad_dev_pmu);
  if (libtpu_rs_get_pmu_telemetry_snapshot(0U, &pmu_snap).code != 0 ||
      pmu_snap.total_step_cycles < 1000ULL ||
      pmu_snap.pll_frequency_khz < 700000U ||
      pmu_snap.calibrated_wall_duration_ns == 0ULL ||
      pmu_snap.ocs_sync_epoch < 1ULL) {
    return 19;
  }
  LibTpuCStatus null_bar2 = libtpu_rs_get_vfio_bar2_stats(NULL);
  if (null_bar2.code == 0) {
    return 19;
  }
  libtpu_rs_status_free(null_bar2);
  LibTpuVfioBar2PinningStats bar2_snap;
  memset(&bar2_snap, 0, sizeof(bar2_snap));
  if (libtpu_rs_get_vfio_bar2_stats(&bar2_snap).code != 0 ||
      bar2_snap.max_bar_vmas_per_chip > 2U) {
    return 19;
  }

  PJRT_Client *don_cli = NULL;
  if (libtpu_rs_client_create(&don_cli).code != 0 || don_cli == NULL) {
    return 20;
  }
  const char *don_mlir =
      "module @c11_don {\n"
      "  func.func @main(%p: tensor<4xf32> {tf.aliasing_output = 0 : i32}, "
      "%g: tensor<4xf32>) -> tensor<4xf32> {\n"
      "    %0 = stablehlo.add %p, %g : tensor<4xf32>\n"
      "    return %0 : tensor<4xf32>\n"
      "  }\n"
      "}\n";
  PJRT_LoadedExecutable *don_exec = NULL;
  if (libtpu_rs_compile(don_cli, "mlir", (const uint8_t *)don_mlir,
                        strlen(don_mlir), &don_exec)
              .code != 0 ||
      don_exec == NULL) {
    return 21;
  }
  const float p_host[4] = {10.0F, 20.0F, 30.0F, 40.0F};
  const float g_host[4] = {1.0F, 2.0F, 3.0F, 4.0F};
  const int64_t vec_dims[1] = {4};
  PJRT_Buffer *b_param = NULL;
  PJRT_Buffer *b_grad = NULL;
  if (libtpu_rs_buffer_from_host(don_cli, 0U, 11, vec_dims, 1U,
                                 (const uint8_t *)p_host, sizeof(p_host),
                                 &b_param)
              .code != 0 ||
      libtpu_rs_buffer_from_host(don_cli, 0U, 11, vec_dims, 1U,
                                 (const uint8_t *)g_host, sizeof(g_host),
                                 &b_grad)
              .code != 0) {
    return 22;
  }
  /* 1. Override donation via non_donatable_indices = {0} -> b_param stays alive
   */
  const PJRT_Buffer *don_ins[2] = {b_param, b_grad};
  const int64_t keep_idx[1] = {0};
  PJRT_Buffer *out_kept = NULL;
  if (libtpu_rs_execute_with_options(don_exec, 0U, don_ins, 2U, keep_idx, 1U,
                                     &out_kept, 1U)
              .code != 0 ||
      libtpu_rs_buffer_is_deleted(b_param)) {
    return 23;
  }
  libtpu_rs_buffer_destroy(out_kept);
  /* 2. Allow zero-copy donation -> b_param becomes logically deleted */
  PJRT_Buffer *out_donated = NULL;
  if (libtpu_rs_execute_with_options(don_exec, 0U, don_ins, 2U, NULL, 0U,
                                     &out_donated, 1U)
              .code != 0 ||
      !libtpu_rs_buffer_is_deleted(b_param)) {
    return 24;
  }
  float donated_vals[4] = {0.0F, 0.0F, 0.0F, 0.0F};
  if (libtpu_rs_buffer_to_host(out_donated, (uint8_t *)donated_vals,
                               sizeof(donated_vals))
              .code != 0 ||
      donated_vals[0] != 11.0F || donated_vals[3] != 44.0F) {
    return 25;
  }
  /* 3. Re-submitting already-deleted b_param fails cleanly with conflict error
   */
  PJRT_Buffer *out_err = NULL;
  LibTpuCStatus conflict_st = libtpu_rs_execute_with_options(
      don_exec, 0U, don_ins, 2U, NULL, 0U, &out_err, 1U);
  if (conflict_st.code == 0) {
    return 26;
  }
  libtpu_rs_status_free(conflict_st);
  libtpu_rs_buffer_destroy(out_donated);
  libtpu_rs_buffer_destroy(b_param);
  libtpu_rs_buffer_destroy(b_grad);
  libtpu_rs_executable_destroy(don_exec);

  /* Phase 2 §5.2 C11 `libtpu_rs_load_tensor_from_file_p2p` */
  const char *c11_ckpt_path = "/tmp/libtpu_c11_p2p_test.safetensors";
  FILE *ckpt_fp = fopen(c11_ckpt_path, "wb");
  if (ckpt_fp == NULL) {
    return 27;
  }
  const float p2p_src[4] = {2.5F, 5.0F, 7.5F, 10.0F};
  if (fwrite(p2p_src, sizeof(float), 4U, ckpt_fp) != 4U) {
    fclose(ckpt_fp);
    return 27;
  }
  fclose(ckpt_fp);
  PJRT_Buffer *p2p_buf = NULL;
  LibTpuCStatus p2p_strict_err = libtpu_rs_load_tensor_from_file_p2p(
      don_cli, 0U, 11, vec_dims, 1U, c11_ckpt_path, 0ULL, true, &p2p_buf);
  if (p2p_strict_err.code == 0) {
    return 28;
  }
  libtpu_rs_status_free(p2p_strict_err);
  if (libtpu_rs_load_tensor_from_file_p2p(don_cli, 0U, 11, vec_dims, 1U,
                                          c11_ckpt_path, 0ULL, false, &p2p_buf)
              .code != 0 ||
      p2p_buf == NULL) {
    return 29;
  }
  float p2p_dst[4] = {0.0F, 0.0F, 0.0F, 0.0F};
  if (libtpu_rs_buffer_to_host(p2p_buf, (uint8_t *)p2p_dst, sizeof(p2p_dst))
              .code != 0 ||
      p2p_dst[0] != 2.5F || p2p_dst[3] != 10.0F) {
    return 30;
  }
  libtpu_rs_buffer_destroy(p2p_buf);
  (void)remove(c11_ckpt_path);

  /* Phase 2 §5.3 C11 `libtpu_rs_load_safetensors_sharded_p2p` */
  _Static_assert(sizeof(LibTpuSafetensorsP2pLoadArgs) == 64,
                 "C11 LibTpuSafetensorsP2pLoadArgs == 64");
  const char *c11_st_path = "/tmp/libtpu_c11_sharded_test.safetensors";
  const char *c11_st_hdr =
      "{\"w\":{\"dtype\":\"F32\",\"shape\":[4],\"data_offsets\":[0,16]}} ";
  const uint64_t c11_st_hdr_len = 56ULL;
  FILE *st_fp = fopen(c11_st_path, "wb");
  if (st_fp == NULL) {
    return 31;
  }
  if (fwrite(&c11_st_hdr_len, sizeof(uint64_t), 1U, st_fp) != 1U ||
      fwrite(c11_st_hdr, 1U, 56U, st_fp) != 56U ||
      fwrite(p2p_src, sizeof(float), 4U, st_fp) != 4U) {
    fclose(st_fp);
    return 31;
  }
  fclose(st_fp);
  const uint32_t st_dev0 = 0U;
  PJRT_Buffer *st_out_buf = NULL;
  LibTpuSafetensorsP2pLoadArgs st_args = {sizeof(LibTpuSafetensorsP2pLoadArgs),
                                          don_cli,
                                          c11_st_path,
                                          "w",
                                          &st_dev0,
                                          1U,
                                          0U,
                                          true,
                                          {0U, 0U, 0U, 0U, 0U, 0U},
                                          &st_out_buf};
  LibTpuCStatus st_strict_err =
      libtpu_rs_load_safetensors_sharded_p2p(&st_args);
  if (st_strict_err.code == 0) {
    return 32;
  }
  libtpu_rs_status_free(st_strict_err);
  st_args.strict_p2p = false;
  if (libtpu_rs_load_safetensors_sharded_p2p(&st_args).code != 0 ||
      st_out_buf == NULL) {
    return 33;
  }
  float st_dst[4] = {0.0F, 0.0F, 0.0F, 0.0F};
  if (libtpu_rs_buffer_to_host(st_out_buf, (uint8_t *)st_dst, sizeof(st_dst))
              .code != 0 ||
      st_dst[0] != 2.5F || st_dst[3] != 10.0F) {
    return 34;
  }
  libtpu_rs_buffer_destroy(st_out_buf);
  (void)remove(c11_st_path);

  /* Phase 2 §5.3 C11 `libtpu_rs_load_orbax_ocdbt_sharded_p2p` */
  _Static_assert(sizeof(LibTpuOrbaxP2pLoadArgs) == 64,
                 "C11 LibTpuOrbaxP2pLoadArgs == 64");
  const char *c11_orb_path = "/tmp/libtpu_c11_orbax_test.ocdbt";
  const uint8_t orb_magic[8] = {'O', 'C', 'D', 'B', 'T', 0U, 1U, 0U};
  const char c11_orb_hdr[] =
      "{\"format\":\"orbax_ocdbt_zarr_v3\",\"arrays\":{\"w\":{\"data_type\":"
      "\"float32\",\"shape\":[4],\"chunk_grid\":[4,1],\"chunks\":[{\"offset\":"
      "0,"
      "\"length\":16}]}}}";
  const uint64_t c11_orb_hdr_len = (uint64_t)(sizeof(c11_orb_hdr) - 1U);
  FILE *orb_fp = fopen(c11_orb_path, "wb");
  if (orb_fp == NULL) {
    return 35;
  }
  if (fwrite(orb_magic, 1U, 8U, orb_fp) != 8U ||
      fwrite(&c11_orb_hdr_len, sizeof(uint64_t), 1U, orb_fp) != 1U ||
      fwrite(c11_orb_hdr, 1U, sizeof(c11_orb_hdr) - 1U, orb_fp) !=
          (sizeof(c11_orb_hdr) - 1U) ||
      fwrite(p2p_src, sizeof(float), 4U, orb_fp) != 4U) {
    fclose(orb_fp);
    return 35;
  }
  fclose(orb_fp);
  PJRT_Buffer *orb_out_buf = NULL;
  LibTpuOrbaxP2pLoadArgs orb_args = {sizeof(LibTpuOrbaxP2pLoadArgs),
                                     don_cli,
                                     c11_orb_path,
                                     "w",
                                     &st_dev0,
                                     1U,
                                     0U,
                                     true,
                                     {0U, 0U, 0U, 0U, 0U, 0U},
                                     &orb_out_buf};
  LibTpuCStatus orb_strict_err =
      libtpu_rs_load_orbax_ocdbt_sharded_p2p(&orb_args);
  if (orb_strict_err.code == 0) {
    return 36;
  }
  libtpu_rs_status_free(orb_strict_err);
  orb_args.strict_p2p = false;
  if (libtpu_rs_load_orbax_ocdbt_sharded_p2p(&orb_args).code != 0 ||
      orb_out_buf == NULL) {
    return 37;
  }
  float orb_dst[4] = {0.0F, 0.0F, 0.0F, 0.0F};
  if (libtpu_rs_buffer_to_host(orb_out_buf, (uint8_t *)orb_dst, sizeof(orb_dst))
              .code != 0 ||
      orb_dst[0] != 2.5F || orb_dst[3] != 10.0F) {
    return 38;
  }
  libtpu_rs_buffer_destroy(orb_out_buf);
  (void)remove(c11_orb_path);

  /* Phase 5 §8.3 C11 `libtpu_rs_merge_multihost_xspace_pb` */
  _Static_assert(sizeof(LibTpuMultiHostXSpaceMergeArgs) == 80,
                 "C11 LibTpuMultiHostXSpaceMergeArgs == 80");
  const uint32_t xsp_hosts[2] = {0U, 1U};
  const int64_t xsp_bad_skew[2] = {0LL, 250LL};
  const int64_t xsp_good_skew[2] = {4LL, -8LL};
  const uint8_t xsp_empty = 0U;
  const uint8_t *xsp_ptrs[2] = {&xsp_empty, &xsp_empty};
  const size_t xsp_lens[2] = {0U, 0U};
  size_t xsp_merged_len = 0U;
  LibTpuMultiHostXSpaceMergeArgs xsp_args = {
      sizeof(LibTpuMultiHostXSpaceMergeArgs),
      7U,
      2U,
      50ULL,
      xsp_hosts,
      xsp_bad_skew,
      xsp_ptrs,
      xsp_lens,
      NULL,
      0U,
      &xsp_merged_len};
  LibTpuCStatus xsp_skew_err = libtpu_rs_merge_multihost_xspace_pb(&xsp_args);
  if (xsp_skew_err.code == 0) {
    return 39;
  }
  libtpu_rs_status_free(xsp_skew_err);
  xsp_args.ptp_offsets_ns = xsp_good_skew;
  if (libtpu_rs_merge_multihost_xspace_pb(&xsp_args).code != 0 ||
      xsp_merged_len == 0U) {
    return 40;
  }
  xsp_args.ptp_offsets_ns = xsp_bad_skew;
  LibTpuCStatus xsp_mr_err = libtpu_rs_merge_multihost_xspace(&xsp_args);
  if (xsp_mr_err.code == 0) {
    return 40;
  }
  libtpu_rs_status_free(xsp_mr_err);
  xsp_args.ptp_offsets_ns = xsp_good_skew;
  xsp_merged_len = 0U;
  if (libtpu_rs_merge_multihost_xspace(&xsp_args).code != 0 ||
      xsp_merged_len == 0U) {
    return 40;
  }

  /* Phase 9 §12.1 C11 `libtpu_rs_query_hardware_sensor_telemetry` */
  _Static_assert(sizeof(LibTpuHardwareSensorTelemetry) == 64,
                 "C11 LibTpuHardwareSensorTelemetry == 64");
  LibTpuCStatus sens_null_err =
      libtpu_rs_query_hardware_sensor_telemetry(0U, NULL);
  if (sens_null_err.code == 0) {
    return 41;
  }
  libtpu_rs_status_free(sens_null_err);
  LibTpuHardwareSensorTelemetry c11_sens;
  LibTpuCStatus sens_oob_err =
      libtpu_rs_query_hardware_sensor_telemetry(99U, &c11_sens);
  if (sens_oob_err.code == 0) {
    return 42;
  }
  libtpu_rs_status_free(sens_oob_err);
  if (libtpu_rs_query_hardware_sensor_telemetry(0U, &c11_sens).code != 0 ||
      c11_sens.thermal_millicelsius == 0U || c11_sens.power_milliwatts == 0U ||
      c11_sens.hbm_capacity_bytes == 0ULL) {
    return 43;
  }

  /* Phase 2 §5.2 C11 `libtpu_rs_query_host_simd_capabilities` */
  _Static_assert(sizeof(LibTpuHostSimdCapabilities) == 64,
                 "C11 LibTpuHostSimdCapabilities == 64");
  LibTpuCStatus simd_null_err = libtpu_rs_query_host_simd_capabilities(NULL);
  if (simd_null_err.code == 0) {
    return 44;
  }
  libtpu_rs_status_free(simd_null_err);
  LibTpuHostSimdCapabilities c11_simd;
  if (libtpu_rs_query_host_simd_capabilities(&c11_simd).code != 0 ||
      c11_simd.active_gemm_workers == 0U || c11_simd.virtual_chip_count == 0U ||
      c11_simd.subteam_threads_per_chip == 0U ||
      c11_simd.emulated_hbm_quota_bytes == 0ULL) {
    return 45;
  }

  /* Phase 6 §9.3 C11 `libtpu_rs_lower_hlo_to_wgsl_bundle_proto` */
  _Static_assert(sizeof(LibTpuLowerWgslBundleArgs) == 80,
                 "C11 LibTpuLowerWgslBundleArgs == 80");
  LibTpuCStatus wgsl_null_err = libtpu_rs_lower_hlo_to_wgsl_bundle_proto(NULL);
  if (wgsl_null_err.code == 0) {
    return 46;
  }
  libtpu_rs_status_free(wgsl_null_err);
  size_t wgsl_out_len = 0U;
  uint8_t wgsl_buf[4096];
  LibTpuLowerWgslBundleArgs wgsl_args = {sizeof(LibTpuLowerWgslBundleArgs),
                                         "mlir",
                                         4U,
                                         (const uint8_t *)(uintptr_t)mlir_src,
                                         sizeof(mlir_src) - 1U,
                                         7,
                                         1U,
                                         1U,
                                         1U,
                                         wgsl_buf,
                                         sizeof(wgsl_buf),
                                         &wgsl_out_len};
  LibTpuCStatus wgsl_ok = libtpu_rs_lower_hlo_to_wgsl_bundle_proto(&wgsl_args);
  if (wgsl_ok.code != 0 || wgsl_out_len == 0U) {
    libtpu_rs_status_free(wgsl_ok);
    return 47;
  }

  /* Phase 5 §8.2 C11 0.0.55 StepWatch attributed_cause & StridedGatherSpec */
  if (strcmp(libtpu_c11_stepwatch_attributed_cause_name(-1),
             "STEPWATCH_CAUSE_UNSPECIFIED") != 0 ||
      strcmp(libtpu_c11_stepwatch_attributed_cause_name(99),
             "STEPWATCH_CAUSE_UNSPECIFIED") != 0 ||
      strcmp(libtpu_c11_stepwatch_attributed_cause_name(
                 LIBTPU_STEPWATCH_CAUSE_MXLA_D2H_DMA),
             "MXLA_D2H_DMA") != 0) {
    return 48;
  }
  const uint8_t sg_src[24] = {0U,  1U,  2U,  3U,  4U,  5U,  6U,  7U,
                              8U,  9U,  10U, 11U, 12U, 13U, 14U, 15U,
                              16U, 17U, 18U, 19U, 20U, 21U, 22U, 23U};
  uint8_t sg_dst[24] = {0U};
  const size_t sg_counts[3] = {2U, 1U, 3U};
  const ptrdiff_t sg_strides[3] = {12, 4, -4};
  const LibTpuStridedGatherSpec sg_ok = {4U, 3U, sg_counts, 8, 24U, sg_strides};
  if (libtpu_c11_strided_gather(&sg_ok, sg_src, 24U, sg_dst, 24U) != 0 ||
      sg_dst[0] != 8U || sg_dst[4] != 4U || sg_dst[8] != 0U ||
      sg_dst[12] != 20U || sg_dst[20] != 12U) {
    return 49;
  }
  const LibTpuStridedGatherSpec sg_scalar = {4U, 0U, NULL, 0, 4U, NULL};
  const size_t zero_cnt[1] = {0U};
  const ptrdiff_t zero_str[1] = {4};
  const LibTpuStridedGatherSpec sg_empty = {4U, 1U, zero_cnt, 0, 4U, zero_str};
  const LibTpuStridedGatherSpec sg_zero_el = {0U, 1U, sg_counts,
                                              0,  4U, sg_strides};
  const LibTpuStridedGatherSpec sg_bad_rk = {4U, 7U, sg_counts,
                                             0,  4U, sg_strides};
  const LibTpuStridedGatherSpec sg_no_cnt = {4U, 1U, NULL, 0, 4U, sg_strides};
  const LibTpuStridedGatherSpec sg_no_str = {4U, 1U, sg_counts, 0, 4U, NULL};
  const LibTpuStridedGatherSpec sg_neg_off = {4U, 1U, sg_counts,
                                              -4, 4U, sg_strides};
  const LibTpuStridedGatherSpec sg_oob_win = {4U, 1U,  sg_counts,
                                              0,  32U, sg_strides};
  const LibTpuStridedGatherSpec sg_underflow = {4U, 3U,  sg_counts,
                                                4,  24U, sg_strides};
  const LibTpuStridedGatherSpec sg_overflow = {4U, 3U,  sg_counts,
                                               16, 24U, sg_strides};
  if (libtpu_c11_strided_gather(&sg_scalar, sg_src, 24U, sg_dst, 4U) != 0 ||
      libtpu_c11_strided_gather(&sg_empty, NULL, 24U, NULL, 0U) != 0 ||
      libtpu_c11_strided_gather(NULL, sg_src, 24U, sg_dst, 24U) == 0 ||
      libtpu_c11_strided_gather(&sg_zero_el, sg_src, 24U, sg_dst, 24U) == 0 ||
      libtpu_c11_strided_gather(&sg_bad_rk, sg_src, 24U, sg_dst, 24U) == 0 ||
      libtpu_c11_strided_gather(&sg_no_cnt, sg_src, 24U, sg_dst, 24U) == 0 ||
      libtpu_c11_strided_gather(&sg_no_str, sg_src, 24U, sg_dst, 24U) == 0 ||
      libtpu_c11_strided_gather(&sg_neg_off, sg_src, 24U, sg_dst, 24U) == 0 ||
      libtpu_c11_strided_gather(&sg_oob_win, sg_src, 24U, sg_dst, 24U) == 0 ||
      libtpu_c11_strided_gather(&sg_ok, NULL, 24U, sg_dst, 24U) == 0 ||
      libtpu_c11_strided_gather(&sg_ok, sg_src, 24U, NULL, 24U) == 0 ||
      libtpu_c11_strided_gather(&sg_ok, sg_src, 24U, sg_dst, 8U) == 0 ||
      libtpu_c11_strided_gather(&sg_underflow, sg_src, 24U, sg_dst, 24U) == 0 ||
      libtpu_c11_strided_gather(&sg_overflow, sg_src, 24U, sg_dst, 24U) == 0) {
    return 50;
  }

  libtpu_rs_client_destroy(don_cli);
  return 0;
}
