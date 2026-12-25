//! Opaque PJRT C API handles, common `#[repr(C)]` descriptors, and the [`PjrtArgsStruct`] trait.

use crate::pjrt_types::PJRT_Extension_Base;
use libtpu_core::error::LibTpuError;
use libtpu_core::pjrt::{
    PjrtCoreAsyncTransferManager, PjrtCoreBuffer, PjrtCoreClient, PjrtCoreCopyToDeviceStream,
    PjrtCoreDevice, PjrtCoreDeviceDescription, PjrtCoreEvent, PjrtCoreExecutable,
    PjrtCoreLoadedExecutable, PjrtCoreMemory, PjrtCoreTopology,
};
use std::ffi::CString;
use std::os::raw::c_char;

/// Opaque C handle wrapping a [`LibTpuError`] and its cached null-terminated message.
#[derive(Debug)]
pub struct PJRT_Error {
    /// Underlying core error.
    pub error: LibTpuError,
    /// Cached C-compatible error message string.
    pub c_message: CString,
}

/// Lifetime-bound extension state arena owned directly by a [`PJRT_Client`] instance.
#[derive(Debug, Default)]
pub struct ClientExtensionArena {
    /// Registered `PJRT_Callback_Extension` callbacks (`callback_type -> (fn_addr, user_arg)`).
    pub callback_registry: std::collections::BTreeMap<i64, (usize, usize)>,
    /// Cross-host transfer payload mailboxes (`tag -> bytes`).
    pub cross_host_mailboxes: std::collections::BTreeMap<usize, Vec<u8>>,
    /// Cancelled cross-host tags (`tag -> status_code`).
    pub cross_host_cancelled_tags: std::collections::BTreeMap<usize, i32>,
    /// Completed cross-host transfer count on this client.
    pub cross_host_transfers: usize,
    /// Registered XLA transform passes (`name -> pass_id`).
    pub transform_passes: std::collections::BTreeMap<String, usize>,
    /// Lifetime-bound byte buffers owned by this client until `PJRT_Client_Destroy`.
    pub owned_buffers: Vec<Box<[u8]>>,
}

/// Lifetime-bound extension state arena owned directly by a [`PJRT_Executable`] instance.
#[derive(Debug, Default)]
pub struct ExecutableExtensionArena {
    /// Mutable `TpuCompilationEnvironmentProto` overrides bound to this executable.
    pub tpu_compilation_env: libtpu_core::proto::TpuCompilationEnvironmentProto,
    /// Number of compilation environment field overrides applied.
    pub overrides_count: usize,
    /// Lifetime-bound serialized buffers owned by this executable until `PJRT_Executable_Destroy`.
    pub owned_buffers: Vec<Box<[u8]>>,
    /// Cached `PJRT_Layouts_MemoryLayout*` handles for each input parameter shape.
    pub parameter_layout_ptrs: Vec<*mut PJRT_Layouts_MemoryLayout>,
    /// Cached `PJRT_Layouts_MemoryLayout*` handles for each output shape.
    pub output_layout_ptrs: Vec<*mut PJRT_Layouts_MemoryLayout>,
}

impl Drop for ExecutableExtensionArena {
    fn drop(&mut self) {
        for &ptr in self
            .parameter_layout_ptrs
            .iter()
            .chain(self.output_layout_ptrs.iter())
        {
            drop(crate::pjrt_helpers::take_live_handle(ptr));
        }
    }
}

/// Opaque C handle wrapping a [`PjrtCoreClient`].
#[derive(Debug)]
pub struct PJRT_Client {
    /// Underlying core client state.
    pub inner: PjrtCoreClient,
    /// Cached platform name (`"tpu"`).
    pub platform_name: CString,
    /// Cached platform version string.
    pub platform_version: CString,
    /// Heap-allocated device wrappers owned by this client.
    pub device_ptrs: Vec<*mut PJRT_Device>,
    /// Heap-allocated addressable device pointers.
    pub addressable_device_ptrs: Vec<*mut PJRT_Device>,
    /// Heap-allocated memory space wrappers owned by this client.
    pub memory_ptrs: Vec<*mut PJRT_Memory>,
    /// Heap-allocated topology wrapper owned by this client.
    pub topology_ptr: *mut PJRT_TopologyDescription,
    /// Optional distributed key-value store `kv_get` callback pointer.
    pub kv_get_callback: *const std::ffi::c_void,
    /// Optional distributed key-value store `kv_get` user argument.
    pub kv_get_user_arg: *mut std::ffi::c_void,
    /// Optional distributed key-value store `kv_put` callback pointer.
    pub kv_put_callback: Option<
        unsafe extern "C" fn(
            *mut crate::pjrt_types::PJRT_KeyValuePutCallback_Args,
        ) -> *mut PJRT_Error,
    >,
    /// Optional distributed key-value store `kv_put` user argument.
    pub kv_put_user_arg: *mut std::ffi::c_void,
    /// Optional distributed key-value store `kv_try_get` callback pointer.
    pub kv_try_get_callback: *const std::ffi::c_void,
    /// Optional distributed key-value store `kv_try_get` user argument.
    pub kv_try_get_user_arg: *mut std::ffi::c_void,
    /// Lifetime-bound extension state arena freed when this client is destroyed.
    pub ext_arena: parking_lot::Mutex<ClientExtensionArena>,
}

/// Opaque C handle wrapping a [`PjrtCoreDeviceDescription`].
#[derive(Debug)]
pub struct PJRT_DeviceDescription {
    /// Underlying core device description.
    pub inner: PjrtCoreDeviceDescription,
    /// Heap-pinned 3D chip coordinates `[x, y, z]` referenced by `attributes[2]`.
    pub coords_heap: Box<[i64; 3]>,
    /// Per-device `PJRT_NamedValue` attributes (`device_kind`, `core_on_chip`, `coords`, `num_cores`).
    pub attributes: [PJRT_NamedValue; 4],
}

impl PJRT_DeviceDescription {
    /// Constructs a [`PJRT_DeviceDescription`] with precomputed per-device `PJRT_NamedValue` attributes.
    ///
    /// # Arguments
    ///
    /// * `inner` - Core device description.
    #[must_use]
    pub fn new(inner: PjrtCoreDeviceDescription) -> Self {
        let coords_heap = Box::new(inner.coords_attr);
        let coords_ptr = coords_heap.as_ptr() as usize;
        let kind_ptr = inner.kind_str.as_ptr() as usize;
        let kind_len = inner.kind_str.len();
        let core_val = usize::from_ne_bytes(i64::from(inner.spec.core_on_chip.0).to_ne_bytes());
        let cores_per_device = i64::from(
            inner.spec.generation.tensor_cores_per_chip()
                / inner.spec.generation.logical_devices_per_chip(),
        );
        let num_cores_val = usize::from_ne_bytes(cores_per_device.to_ne_bytes());
        let attributes = [
            PJRT_NamedValue {
                struct_size: size_of::<PJRT_NamedValue>(),
                extension_start: std::ptr::null_mut(),
                name: c"device_kind".as_ptr(),
                name_size: 11,
                value_type_and_pad: 0, // PJRT_NamedValue_kString
                value_payload: kind_ptr,
                value_size: kind_len,
            },
            PJRT_NamedValue {
                struct_size: size_of::<PJRT_NamedValue>(),
                extension_start: std::ptr::null_mut(),
                name: c"core_on_chip".as_ptr(),
                name_size: 12,
                value_type_and_pad: 1, // PJRT_NamedValue_kInt64
                value_payload: core_val,
                value_size: 1,
            },
            PJRT_NamedValue {
                struct_size: size_of::<PJRT_NamedValue>(),
                extension_start: std::ptr::null_mut(),
                name: c"coords".as_ptr(),
                name_size: 6,
                value_type_and_pad: 2, // PJRT_NamedValue_kInt64List
                value_payload: coords_ptr,
                value_size: 3,
            },
            PJRT_NamedValue {
                struct_size: size_of::<PJRT_NamedValue>(),
                extension_start: std::ptr::null_mut(),
                name: c"num_cores".as_ptr(),
                name_size: 9,
                value_type_and_pad: 1, // PJRT_NamedValue_kInt64
                value_payload: num_cores_val,
                value_size: 1,
            },
        ];
        Self {
            inner,
            coords_heap,
            attributes,
        }
    }
}

/// Opaque C handle wrapping a [`PjrtCoreDevice`].
#[derive(Debug)]
pub struct PJRT_Device {
    /// Underlying core device.
    pub inner: PjrtCoreDevice,
    /// Owned pointer to the device description wrapper.
    pub desc_ptr: *mut PJRT_DeviceDescription,
    /// Default HBM memory space wrapper pointer for this device.
    pub default_memory_ptr: *mut PJRT_Memory,
    /// Memory space wrapper pointers addressable by this device.
    pub addressable_memory_ptrs: Vec<*mut PJRT_Memory>,
    /// Shared reference to the underlying hardware abstraction layer.
    pub hal: std::sync::Arc<dyn libtpu_core::hal::TpuHal>,
}

/// Opaque C handle wrapping a [`PjrtCoreMemory`] with `OpenXLA` PJRT `v0.118+` inline fields.
#[repr(C)]
#[derive(Debug)]
pub struct PJRT_Memory {
    /// Null C API `PJRT_Memory_FunctionTable*` header at offset `0x00` (`OpenXLA` PJRT `>= v0.105`).
    pub c_api_ext_base: *const std::ffi::c_void,
    /// Inline `local_device_id` (`OpenXLA` PJRT `>= v0.118`, offset `0x08`).
    pub c_api_local_device_id: i32,
    /// Inline `memory_kind_id` (`OpenXLA` PJRT `>= v0.118`, offset `0x0C`).
    pub c_api_memory_kind_id: i32,
    /// Underlying core memory space.
    pub inner: PjrtCoreMemory,
    /// Device wrapper pointers that can address this memory space.
    pub addressable_by_device_ptrs: Vec<*mut PJRT_Device>,
}

const _: () = assert!(std::mem::offset_of!(PJRT_Memory, c_api_ext_base) == 0x00);
const _: () = assert!(std::mem::offset_of!(PJRT_Memory, c_api_local_device_id) == 0x08);
const _: () = assert!(std::mem::offset_of!(PJRT_Memory, c_api_memory_kind_id) == 0x0C);

/// Opaque C handle wrapping a [`PjrtCoreBuffer`].
#[derive(Debug)]
pub struct PJRT_Buffer {
    /// Underlying core buffer.
    pub inner: PjrtCoreBuffer,
    /// Owning device wrapper pointer.
    pub device_ptr: *mut PJRT_Device,
    /// Owning memory wrapper pointer.
    pub memory_ptr: *mut PJRT_Memory,
    /// Flattened tile dimensions for `PJRT_Buffer_GetMemoryLayout`.
    pub tile_dims_flat: smallvec::SmallVec<[i64; 4]>,
    /// Number of dimensions per tile for `PJRT_Buffer_GetMemoryLayout`.
    pub tile_dim_sizes: smallvec::SmallVec<[usize; 2]>,
    /// Precomputed dynamic dimension indices for `PJRT_Buffer_DynamicDimensionIndices`.
    pub dynamic_dim_indices: smallvec::SmallVec<[usize; 2]>,
}

impl PJRT_Buffer {
    /// Constructs a [`PJRT_Buffer`] with precomputed C ABI tile dimension vectors from `inner.shape.layout`.
    ///
    /// # Arguments
    ///
    /// * `inner` - Core buffer instance.
    /// * `device_ptr` - Owning device wrapper pointer.
    /// * `memory_ptr` - Owning memory wrapper pointer.
    #[inline]
    #[must_use]
    pub fn new(
        inner: PjrtCoreBuffer,
        device_ptr: *mut PJRT_Device,
        memory_ptr: *mut PJRT_Memory,
    ) -> Self {
        let (tile_dims_flat, tile_dim_sizes) = match &inner.shape.layout {
            libtpu_core::types::MemoryLayout::Tiled {
                tile_dims,
                tile_dim_sizes,
                ..
            } => (
                smallvec::SmallVec::from_slice(tile_dims),
                if tile_dim_sizes.is_empty() {
                    smallvec::smallvec![tile_dims.len()]
                } else {
                    smallvec::SmallVec::from_slice(tile_dim_sizes)
                },
            ),
            libtpu_core::types::MemoryLayout::Strides { byte_strides } => (
                smallvec::SmallVec::from_slice(byte_strides),
                smallvec::smallvec![byte_strides.len()],
            ),
        };
        let dynamic_dim_indices = inner
            .shape
            .dynamic_dims
            .iter()
            .enumerate()
            .filter_map(|(idx, &is_dyn)| is_dyn.then_some(idx))
            .collect();
        Self {
            inner,
            device_ptr,
            memory_ptr,
            tile_dims_flat,
            tile_dim_sizes,
            dynamic_dim_indices,
        }
    }
}

/// Opaque C handle wrapping a [`PjrtCoreExecutable`].
#[derive(Debug)]
pub struct PJRT_Executable {
    /// Underlying core executable.
    pub inner: PjrtCoreExecutable,
    /// Precomputed output element type codes (`PJRT_Buffer_Type`).
    pub output_element_types: Vec<i32>,
    /// Flattened output dimensions across all outputs.
    pub output_dims_flat: Vec<i64>,
    /// Number of dimensions for each output.
    pub output_dim_sizes: Vec<usize>,
    /// Per-output memory kind C string pointers (`"device"`).
    pub output_memory_kind_ptrs: Vec<*const c_char>,
    /// Per-output memory kind byte lengths (`6`).
    pub output_memory_kind_sizes: Vec<usize>,
    /// Per-parameter memory kind C string pointers (`"device"`).
    pub param_memory_kind_ptrs: Vec<*const c_char>,
    /// Per-parameter memory kind byte lengths (`6`).
    pub param_memory_kind_sizes: Vec<usize>,
    /// Precomputed cost analysis `PJRT_NamedValue` properties (`flops`, `transcendentals`, `bytes_accessed`).
    pub cost_properties: [PJRT_NamedValue; 3],
    /// Owned serialized `xla.OpSharding` blobs for each parameter.
    pub param_sharding_blobs: Vec<Box<[u8]>>,
    /// Stable C byte pointers into `param_sharding_blobs` for `PJRT_Shardings_ParameterShardings`.
    pub param_sharding_ptrs: Vec<*const c_char>,
    /// Byte lengths corresponding to `param_sharding_ptrs`.
    pub param_sharding_sizes: Vec<usize>,
    /// Owned serialized `xla.OpSharding` blobs for each output.
    pub output_sharding_blobs: Vec<Box<[u8]>>,
    /// Stable C byte pointers into `output_sharding_blobs` for `PJRT_Shardings_OutputShardings`.
    pub output_sharding_ptrs: Vec<*const c_char>,
    /// Byte lengths corresponding to `output_sharding_ptrs`.
    pub output_sharding_sizes: Vec<usize>,
    /// Lifetime-bound extension state arena freed when this executable is destroyed.
    pub ext_arena: parking_lot::Mutex<ExecutableExtensionArena>,
    /// Whether this executable is owned by a `PJRT_LoadedExecutable` (`true`) or standalone (`false`).
    pub owned_by_loaded: std::sync::atomic::AtomicBool,
}

/// Precomputed heap-pinned sharding blobs, C byte pointers, and byte sizes.
type ShardingArenaArrays = (Vec<Box<[u8]>>, Vec<*const c_char>, Vec<usize>);

impl PJRT_Executable {
    /// Encodes a slice of [`libtpu_core::proto::OpShardingProto`] into stable heap-pinned C byte slices.
    ///
    /// # Arguments
    ///
    /// * `shardings` - Slice of [`libtpu_core::proto::OpShardingProto`] messages.
    fn build_sharding_arena(
        shardings: &[libtpu_core::proto::OpShardingProto],
    ) -> ShardingArenaArrays {
        use libtpu_core::proto::ProtoSchemaMessage as _;
        let mut blobs: Vec<Box<[u8]>> = shardings
            .iter()
            .map(|sh| sh.encode_proto().into_boxed_slice())
            .collect();
        let mut ptrs = Vec::with_capacity(blobs.len());
        let mut sizes = Vec::with_capacity(blobs.len());
        for b in &mut blobs {
            ptrs.push(b.as_ptr().cast::<c_char>());
            sizes.push(b.len());
        }
        (blobs, ptrs, sizes)
    }

    /// Constructs a [`PJRT_Executable`] with precomputed C ABI output type, dimension, memory kind, sharding, and cost arrays.
    ///
    /// # Arguments
    ///
    /// * `inner` - Core executable instance.
    #[must_use]
    pub fn new(inner: PjrtCoreExecutable) -> Self {
        let num_outputs = inner.program.output_shapes.len().max(1);
        let num_params = inner.program.parameter_shapes.len();
        let mut output_element_types = Vec::with_capacity(inner.program.output_shapes.len());
        let mut output_dims_flat = Vec::new();
        let mut output_dim_sizes = Vec::with_capacity(inner.program.output_shapes.len());
        for shape in &inner.program.output_shapes {
            output_element_types.push(shape.element_type.as_raw());
            output_dims_flat.extend_from_slice(&shape.dims);
            output_dim_sizes.push(shape.dims.len());
        }
        let output_memory_kind_ptrs = vec![c"device".as_ptr(); num_outputs];
        let output_memory_kind_sizes = vec![6_usize; num_outputs];
        let param_memory_kind_ptrs = vec![c"device".as_ptr(); num_params];
        let param_memory_kind_sizes = vec![6_usize; num_params];
        let (param_sharding_blobs, param_sharding_ptrs, param_sharding_sizes) =
            Self::build_sharding_arena(&inner.program.parameter_shardings);
        let (output_sharding_blobs, output_sharding_ptrs, output_sharding_sizes) =
            Self::build_sharding_arena(&inner.program.output_shardings);
        let cost = inner.cost_analysis();
        let cost_properties = [
            PJRT_NamedValue {
                struct_size: size_of::<PJRT_NamedValue>(),
                extension_start: std::ptr::null_mut(),
                name: c"flops".as_ptr(),
                name_size: 5,
                value_type_and_pad: 3, // PJRT_NamedValue_kFloat
                value_payload: usize::try_from(cost.flops.to_bits()).unwrap_or(0),
                value_size: 1,
            },
            PJRT_NamedValue {
                struct_size: size_of::<PJRT_NamedValue>(),
                extension_start: std::ptr::null_mut(),
                name: c"transcendentals".as_ptr(),
                name_size: 15,
                value_type_and_pad: 3, // PJRT_NamedValue_kFloat
                value_payload: usize::try_from(cost.transcendentals.to_bits()).unwrap_or(0),
                value_size: 1,
            },
            PJRT_NamedValue {
                struct_size: size_of::<PJRT_NamedValue>(),
                extension_start: std::ptr::null_mut(),
                name: c"bytes_accessed".as_ptr(),
                name_size: 14,
                value_type_and_pad: 3, // PJRT_NamedValue_kFloat
                value_payload: usize::try_from(cost.bytes_accessed.to_bits()).unwrap_or(0),
                value_size: 1,
            },
        ];
        Self {
            inner,
            output_element_types,
            output_dims_flat,
            output_dim_sizes,
            output_memory_kind_ptrs,
            output_memory_kind_sizes,
            param_memory_kind_ptrs,
            param_memory_kind_sizes,
            cost_properties,
            param_sharding_blobs,
            param_sharding_ptrs,
            param_sharding_sizes,
            output_sharding_blobs,
            output_sharding_ptrs,
            output_sharding_sizes,
            ext_arena: parking_lot::Mutex::new(ExecutableExtensionArena::default()),
            owned_by_loaded: std::sync::atomic::AtomicBool::new(false),
        }
    }
}

/// Opaque C handle wrapping a [`PjrtCoreLoadedExecutable`].
#[derive(Debug)]
pub struct PJRT_LoadedExecutable {
    /// Underlying core loaded executable.
    pub inner: PjrtCoreLoadedExecutable,
    /// Owned executable wrapper pointer.
    pub executable_ptr: *mut PJRT_Executable,
    /// Addressable device wrapper pointers owned by the parent client.
    pub device_ptrs: Vec<*mut PJRT_Device>,
    /// Pre-bound per-device default `PJRT_Memory*` handles avoiding warm-step device pointer chasing.
    pub default_memory_ptrs: smallvec::SmallVec<[*mut PJRT_Memory; 8]>,
    /// Precomputed logical replica/partition IDs for addressable devices.
    pub logical_device_ids: Vec<PJRT_LogicalDeviceIds>,
}

impl PJRT_LoadedExecutable {
    /// Constructs a [`PJRT_LoadedExecutable`] with precomputed logical device IDs.
    ///
    /// # Arguments
    ///
    /// * `inner` - Core loaded executable instance.
    /// * `executable_ptr` - Owned [`PJRT_Executable`] wrapper pointer.
    /// * `device_ptrs` - Addressable [`PJRT_Device`] wrapper pointers.
    #[must_use]
    pub fn new(
        inner: PjrtCoreLoadedExecutable,
        executable_ptr: *mut PJRT_Executable,
        device_ptrs: Vec<*mut PJRT_Device>,
    ) -> Self {
        // SAFETY: `executable_ptr` is a valid heap-allocated `PJRT_Executable`.
        unsafe {
            (*executable_ptr)
                .owned_by_loaded
                .store(true, std::sync::atomic::Ordering::Release);
        }
        let num_parts = inner.executable.program.num_partitions.max(1);
        let mut logical_device_ids = Vec::with_capacity(inner.addressable_devices.len());
        for (idx, _d) in inner.addressable_devices.iter().enumerate() {
            logical_device_ids.push(PJRT_LogicalDeviceIds {
                replica: i32::try_from(idx / num_parts).unwrap_or(0),
                partition: i32::try_from(idx % num_parts).unwrap_or(0),
            });
        }
        let mut default_memory_ptrs = smallvec::SmallVec::with_capacity(device_ptrs.len());
        for &dev_ptr in &device_ptrs {
            let mem_ptr = if dev_ptr.is_null() {
                std::ptr::null_mut()
            } else {
                // SAFETY: `dev_ptr` is non-null and owned by the parent `PJRT_Client`.
                unsafe { (*dev_ptr).default_memory_ptr }
            };
            default_memory_ptrs.push(mem_ptr);
        }
        Self {
            inner,
            executable_ptr,
            device_ptrs,
            default_memory_ptrs,
            logical_device_ids,
        }
    }
}

/// Opaque C handle wrapping a [`PjrtCoreEvent`].
#[derive(Debug)]
pub struct PJRT_Event {
    /// Underlying core event.
    pub inner: PjrtCoreEvent,
}

/// Opaque C handle wrapping a [`PjrtCoreTopology`].
#[derive(Debug)]
pub struct PJRT_TopologyDescription {
    /// Underlying core topology.
    pub inner: PjrtCoreTopology,
    /// Owned device description pointers.
    pub desc_ptrs: Vec<*mut PJRT_DeviceDescription>,
    /// Whether this topology description represents a clamped subslice (`true`) or full slice (`false`).
    pub is_subslice: std::sync::atomic::AtomicBool,
    /// Lifetime-bound byte buffers owned by this topology description until `PJRT_TopologyDescription_Destroy`.
    pub ext_arena: parking_lot::Mutex<Vec<Box<[u8]>>>,
}

/// Opaque C handle representing a `PJRT_ExecuteContext`.
#[derive(Debug)]
pub struct PJRT_ExecuteContext {
    /// Unique context identifier.
    pub context_id: u64,
}

/// Opaque C handle wrapping a [`PjrtCoreCopyToDeviceStream`].
#[derive(Debug)]
pub struct PJRT_CopyToDeviceStream {
    /// Underlying stream state.
    pub inner: PjrtCoreCopyToDeviceStream,
}

/// Opaque C handle wrapping a [`PjrtCoreAsyncTransferManager`].
#[derive(Debug)]
pub struct PJRT_AsyncHostToDeviceTransferManager {
    /// Underlying async transfer manager.
    pub inner: PjrtCoreAsyncTransferManager,
    /// Target `PJRT_Device*` handle.
    pub device_ptr: *mut PJRT_Device,
    /// Target `PJRT_Memory*` handle.
    pub memory_ptr: *mut PJRT_Memory,
}

/// Heap-allocated serialized artifact and executable metadata holder.
///
/// Backs `PJRT_SerializedExecutable`, `PJRT_SerializedTopology`, `PJRT_SerializedDeviceAssignment`,
/// `PJRT_SerializedCompileOptions`, and `PJRT_ExecutableMetadata_Extension`.
#[repr(C)]
#[derive(Debug)]
pub struct PjrtSerializedArtifact {
    /// C-compatible 16-byte `PJRT_ExecutableMetadata` header (`serialized_metadata`, `serialized_metadata_size`).
    pub raw: crate::extensions::PJRT_ExecutableMetadata,
    /// Owned serialized wire bytes.
    pub bytes: Vec<u8>,
}

/// Heap-allocated communicator handle for `PJRT_Collectives_Extension` (`PJRT_Collectives_Communicator`).
#[repr(C)]
#[derive(Debug)]
pub struct PJRT_Collectives_Communicator {
    /// Core multi-rank collective communicator engine.
    pub inner: libtpu_core::distributed::CollectiveCommunicator,
    /// Unique communicator identifier.
    pub communicator_id: libtpu_core::types::CommunicatorId,
    /// Participating device IDs in the clique.
    pub device_ids: Vec<i32>,
    /// Cached C-string descriptor for `PJRT_Communicator_ToString`.
    pub descriptor: CString,
}

/// Heap-allocated memory layout handle for `PJRT_Layouts_Extension` (`PJRT_Layouts_MemoryLayout`).
#[repr(C)]
#[derive(Debug)]
pub struct PJRT_Layouts_MemoryLayout {
    /// Strongly-typed core [`libtpu_core::types::MemoryLayout`].
    pub layout: libtpu_core::types::MemoryLayout,
    /// Sublane tile dimension (`8`).
    pub sublane_tile: i64,
    /// Lane tile dimension (`128` or `256`).
    pub lane_tile: i64,
}

/// Static/heap-backed memory description structure for `PJRT_MemoryDescriptions_Extension` (`PJRT_MemoryDescription`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PJRT_MemoryDescription {
    /// Strongly-typed memory space classification (`Hbm`, `Vmem`, `Smem`, `HostPinned`, `Cmem`).
    pub kind: libtpu_core::types::MemorySpaceKind,
    /// Numeric kind ID (`0` = HBM, `1` = VMEM, `2` = SMEM, `3` = `HostPinned`, `4` = CMEM).
    pub kind_id: i32,
}

/// Type alias for a heap-allocated executable metadata handle (`PJRT_ExecutableMetadata_Extension`).
pub type PJRT_ExecutableMetadata_Handle = PjrtSerializedArtifact;

/// Heap-allocated raw buffer alias handle for `PJRT_RawBuffer_Extension` (`PJRT_RawBuffer`).
#[repr(C)]
#[derive(Debug)]
pub struct PJRT_RawBuffer {
    /// Target `PJRT_Buffer*` being aliased.
    pub buffer_ptr: *mut PJRT_Buffer,
    /// Target logical [`libtpu_core::types::DeviceId`].
    pub device_id: libtpu_core::types::DeviceId,
    /// Device HBM/VMEM base address.
    pub device_address: libtpu_core::types::DeviceAddress,
    /// On-device size in bytes.
    pub byte_size: libtpu_core::types::ByteSize,
    /// Owning `PJRT_Memory*` handle.
    pub memory_ptr: *mut PJRT_Memory,
    /// Shared reference to the backing hardware abstraction layer for direct offset H2D/D2H transfers.
    pub hal: std::sync::Arc<dyn libtpu_core::hal::TpuHal>,
}

/// Heap-allocated ABI version handle for `PJRT_AbiVersion_Extension` (`PJRT_AbiVersion_Holder`).
#[repr(C)]
#[derive(Debug, Clone)]
pub struct PJRT_AbiVersion_Holder {
    /// Numeric 64-bit platform ID (`TPU_PLATFORM_ID`).
    pub platform_id: u64,
    /// Major ABI version (`0`).
    pub major: u32,
    /// Minor PJRT/runtime ABI version (`119`).
    pub minor: u32,
    /// Patch ABI version (`0` for `0.0.54`).
    pub patch: u32,
    /// Target [`libtpu_core::types::TpuGeneration`] encoded in this ABI descriptor.
    pub generation: libtpu_core::types::TpuGeneration,
    /// Whether this handle represents an executable ABI version (`true`) or runtime ABI version (`false`).
    pub is_executable: bool,
    /// Owned serialized protobuf bytes (`RuntimeAbiVersionProto` or `ExecutableAbiVersionProto`).
    pub proto_bytes: Vec<u8>,
}

/// Type alias for a runtime ABI version handle (`PJRT_AbiVersion_Runtime`).
pub type PJRT_AbiVersion_Runtime = PJRT_AbiVersion_Holder;

/// Type alias for an executable ABI version handle (`PJRT_AbiVersion_Executable`).
pub type PJRT_AbiVersion_Executable = PJRT_AbiVersion_Holder;

/// Heap-allocated multi-slice configuration handle for `PJRT_MultiSlice_Extension` and `PJRT_Megascale_Extension`.
#[repr(C)]
#[derive(Debug, Clone)]
pub struct PJRT_MultiSlice_Config {
    /// Total number of TPU slices in the multi-slice group.
    pub num_slices: u32,
    /// Local slice ID within `0..num_slices`.
    pub slice_id: u32,
    /// Number of logical devices per slice.
    pub num_devices_per_slice: u32,
    /// Unique slice incarnation identifier (`PJRT_Megascale_MultiSliceConfig_GetIncarnationId`).
    pub incarnation_id: u64,
    /// Local host index within this slice (`PJRT_Megascale_MultiSliceConfig_GetLocalHostId`).
    pub local_host_id: i32,
    /// Total number of hosts across slices (`PJRT_Megascale_MultiSliceConfig_GetNumHosts`).
    pub num_hosts: i32,
}

/// Distinct type alias for a Megascale multi-slice configuration handle (`PJRT_Megascale_MultiSliceConfig`).
pub type PJRT_Megascale_MultiSliceConfig = PJRT_MultiSlice_Config;

/// Heap-allocated client context handle for `PJRT_Megascale_Extension`.
#[repr(C)]
#[derive(Debug)]
pub struct PJRT_Megascale_ClientContext {
    /// Unique Megascale context identifier.
    pub context_id: u64,
    /// Active transport type (`0` = Default/ICI, `1` = DCN, `2` = `RoCEv2`).
    pub transport_type: std::sync::atomic::AtomicUsize,
    /// Number of barriers completed on this context.
    pub completed_barriers: std::sync::atomic::AtomicUsize,
    /// Optional registered C error callback function pointer (`usize`).
    pub error_callback_fn: std::sync::atomic::AtomicUsize,
    /// Lifetime-bound serialized telemetry buffers freed when this context is deleted.
    pub metrics_arena: parking_lot::Mutex<Vec<Box<[u8]>>>,
}

impl PJRT_Megascale_ClientContext {
    /// Creates a new [`PJRT_Megascale_ClientContext`] with `context_id` and `transport_type`.
    ///
    /// # Arguments
    ///
    /// * `context_id` - Unique context sequence ID.
    /// * `transport_type` - Initial transport mode (`0` = ICI, `1` = DCN).
    #[must_use]
    pub const fn new(context_id: u64, transport_type: usize) -> Self {
        Self {
            context_id,
            transport_type: std::sync::atomic::AtomicUsize::new(transport_type),
            completed_barriers: std::sync::atomic::AtomicUsize::new(0),
            error_callback_fn: std::sync::atomic::AtomicUsize::new(0),
            metrics_arena: parking_lot::Mutex::new(Vec::new()),
        }
    }
}

/// Heap-allocated phase compiler handle for `PJRT_PhaseCompile_Extension` (`PJRT_PhaseCompile_Compiler`).
#[repr(C)]
#[derive(Debug)]
pub struct PJRT_PhaseCompile_Compiler {
    /// Unique compiler instance ID.
    pub compiler_id: u64,
    /// Number of phases executed on this compiler instance.
    pub phases_executed: usize,
    /// Lifetime-bound phase artifact buffers freed when this compiler is destroyed.
    pub owned_buffers: parking_lot::Mutex<Vec<Box<[u8]>>>,
}

/// Heap-allocated relocatable compilation module handle for `PJRT_PhaseCompile_Extension` (`PJRT_Relocatable`).
#[repr(C)]
#[derive(Debug)]
pub struct PJRT_Relocatable {
    /// Null-terminated relocatable module name bytes (without trailing NUL in slice queries).
    pub name: Vec<u8>,
    /// Deterministic build identifier string bytes.
    pub build_id: Vec<u8>,
    /// Backend call configuration payload bytes.
    pub call_backend_config: Vec<u8>,
    /// Whether this relocatable module has side effects.
    pub has_side_effects: bool,
    /// Parameter `PJRT_Buffer_Type` element type codes.
    pub param_element_types: Vec<i32>,
    /// Output `PJRT_Buffer_Type` element type codes.
    pub output_element_types: Vec<i32>,
    /// Flattened parameter dimensions.
    pub param_dims_flat: Vec<i64>,
    /// Rank of each parameter shape.
    pub param_dim_sizes: Vec<usize>,
    /// Flattened output dimensions.
    pub output_dims_flat: Vec<i64>,
    /// Rank of each output shape.
    pub output_dim_sizes: Vec<usize>,
    /// Cached `PJRT_Layouts_MemoryLayout*` handles for parameters.
    pub param_layout_ptrs: Vec<*mut PJRT_Layouts_MemoryLayout>,
    /// Cached `PJRT_Layouts_MemoryLayout*` handles for outputs.
    pub output_layout_ptrs: Vec<*mut PJRT_Layouts_MemoryLayout>,
    /// Parameter-to-output alias indices (`-1` when unaliased).
    pub param_output_aliases: Vec<i64>,
    /// Serialized `TpuExecutableProto` wire bytes for linking/deserialization.
    pub serialized_bytes: Vec<u8>,
    /// Retained compiled program backing this relocatable module.
    pub program: libtpu_core::compiler::CompiledProgram,
}

impl Drop for PJRT_Relocatable {
    fn drop(&mut self) {
        for &ptr in self
            .param_layout_ptrs
            .iter()
            .chain(self.output_layout_ptrs.iter())
        {
            drop(crate::pjrt_helpers::take_live_handle(ptr));
        }
    }
}

/// Heap-allocated profiler instance handle for `PLUGIN_Profiler_Api` (`PLUGIN_Profiler_Instance`).
#[repr(C)]
#[derive(Debug)]
pub struct PLUGIN_Profiler_Instance {
    /// Independent core profiler state.
    pub inner: libtpu_core::driver::TpuCoreProfiler,
    /// Lifetime-bound serialized `XSpace` buffer retained until the next `CollectData` or `Destroy`.
    pub last_xspace: parking_lot::Mutex<Box<[u8]>>,
}

/// Heap-allocated consumed profiler trace snapshot handle for `PLUGIN_Profiler_Consume` (`0.0.54`).
#[repr(C)]
#[derive(Debug)]
pub struct PLUGIN_Profiler_ConsumeResult {
    /// Consumed wire-encoded `tensorflow.profiler.XSpace` snapshot bytes.
    pub xspace_bytes: Box<[u8]>,
}

/// Program descriptor passed to `PJRT_Client_Compile` (`PJRT_Program`).
#[repr(C)]
#[derive(Debug)]
pub struct PJRT_Program {
    /// Size of this struct.
    pub struct_size: usize,
    /// Extension pointer (`NULL`).
    pub extension_start: *mut PJRT_Extension_Base,
    /// Pointer to program code bytes.
    pub code: *const c_char,
    /// Length of `code` in bytes.
    pub code_size: usize,
    /// Pointer to format string (`"mlir"` or `"hlo"`).
    pub format: *const c_char,
    /// Length of `format` in bytes.
    pub format_size: usize,
}

/// Opaque C handle representing a `PJRT_Stream`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PJRT_Stream {
    /// Stream identifier.
    pub stream_id: u64,
}

/// Opaque C handle representing a `PJRT_AsyncTrackingEvent`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PJRT_AsyncTrackingEvent {
    /// Event identifier.
    pub event_id: u64,
}

/// Opaque C handle representing a `PJRT_SerializedExecutable`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PJRT_SerializedExecutable {
    /// Pointer to serialized bytes.
    pub ptr: *mut u8,
    /// Number of serialized bytes.
    pub len: usize,
}

/// Opaque C handle representing a `PJRT_SerializedTopology`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PJRT_SerializedTopology {
    /// Pointer to serialized bytes.
    pub ptr: *mut u8,
    /// Number of serialized bytes.
    pub len: usize,
}

/// Key-value attribute structure (`PJRT_NamedValue`, `40` bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PJRT_NamedValue {
    /// Size of this struct (`40`).
    pub struct_size: usize,
    /// Extension pointer (`NULL`).
    pub extension_start: *mut PJRT_Extension_Base,
    /// Attribute name pointer.
    pub name: *const c_char,
    /// Attribute name byte length.
    pub name_size: usize,
    /// Value type discriminant (`i32`) and padding (`i32`).
    pub value_type_and_pad: u64,
    /// Union value payload (`int64`, `float`, `bool`, or string/array pointer).
    pub value_payload: usize,
    /// Value array size.
    pub value_size: usize,
}

/// Host send callback function pointer type (`PJRT_SendCallback`).
pub type PjrtSendCallbackFn = unsafe extern "C" fn(
    *mut PJRT_Chunk,
    unsafe extern "C" fn(i32, *const c_char, usize) -> *mut PJRT_Error,
    usize,
    bool,
    *mut std::ffi::c_void,
) -> *mut PJRT_Error;

/// Host receive callback function pointer type (`PJRT_RecvCallback`).
pub type PjrtRecvCallbackFn =
    unsafe extern "C" fn(*mut PJRT_CopyToDeviceStream, *mut std::ffi::c_void);

/// Send callback descriptor (`PJRT_SendCallbackInfo`, `32` bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PJRT_SendCallbackInfo {
    /// Channel identifier.
    pub channel_id: i64,
    /// User callback context pointer.
    pub user_arg: *mut std::ffi::c_void,
    /// Send callback function pointer.
    pub send_callback: Option<PjrtSendCallbackFn>,
    /// Extension pointer (`NULL`).
    pub extension_start: *mut PJRT_Extension_Base,
}

/// Receive callback descriptor (`PJRT_RecvCallbackInfo`, `32` bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PJRT_RecvCallbackInfo {
    /// Channel identifier.
    pub channel_id: i64,
    /// User callback context pointer.
    pub user_arg: *mut std::ffi::c_void,
    /// Receive callback function pointer.
    pub recv_callback: Option<PjrtRecvCallbackFn>,
    /// Extension pointer (`NULL`).
    pub extension_start: *mut PJRT_Extension_Base,
}

/// Execution options passed to `PJRT_LoadedExecutable_Execute` (`PJRT_ExecuteOptions`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PJRT_ExecuteOptions {
    /// Size of this struct.
    pub struct_size: usize,
    /// Extension pointer (`NULL`).
    pub extension_start: *mut PJRT_Extension_Base,
    /// Send callbacks per device.
    pub send_callbacks: *const *const PJRT_SendCallbackInfo,
    /// Receive callbacks per device.
    pub recv_callbacks: *const *const PJRT_RecvCallbackInfo,
    /// Number of send callbacks per device.
    pub num_send_ops: usize,
    /// Number of receive callbacks per device.
    pub num_recv_ops: usize,
    /// Launch identifier (`i32`) and pad (`i32`).
    pub launch_id: i32,
    /// Explicit padding.
    pub pad: i32,
    /// Non-donatable input indices pointer.
    pub non_donatable_input_indices: *const i64,
    /// Number of non-donatable input indices.
    pub num_non_donatable_input_indices: usize,
    /// Optional execution context handle.
    pub context: *mut PJRT_ExecuteContext,
}

/// Memory layout descriptor (`PJRT_Buffer_MemoryLayout`, `48` bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PJRT_Buffer_MemoryLayout {
    /// Size of this struct (`48`).
    pub struct_size: usize,
    /// Extension pointer (`NULL`).
    pub extension_start: *mut PJRT_Extension_Base,
    /// Minor-to-major dimension ordering or byte strides pointer.
    pub minor_to_major: *const i64,
    /// Number of minor-to-major dimensions.
    pub minor_to_major_size: usize,
    /// Tile dimensions pointer.
    pub tile_dims: *const i64,
    /// Number of tile dimensions (`usize`) and layout type (`i32`).
    pub tile_dim_sizes: *const usize,
}

/// Transfer metadata structure (`PJRT_TransferMetadata`, `24` bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PJRT_TransferMetadata {
    /// Size of this struct (`24`).
    pub struct_size: usize,
    /// Extension pointer (`NULL`).
    pub extension_start: *mut PJRT_Extension_Base,
    /// Metadata flags.
    pub flags: u64,
}

/// Logical `(replica, partition)` device ID pair (`PJRT_LogicalDeviceIds`, `8` bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PJRT_LogicalDeviceIds {
    /// Replica index.
    pub replica: i32,
    /// Partition index.
    pub partition: i32,
}

/// Shape specification for async H2D transfer (`PJRT_ShapeSpec`, `40` bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PJRT_ShapeSpec {
    /// Size of this struct (`40`).
    pub struct_size: usize,
    /// Extension pointer (`NULL`).
    pub extension_start: *mut PJRT_Extension_Base,
    /// Dimensions array pointer.
    pub dims: *const i64,
    /// Number of dimensions.
    pub num_dims: usize,
    /// Element type (`i32`) and padding (`i32`).
    pub element_type: i32,
    /// Explicit padding.
    pub pad: i32,
}

/// Host chunk passed to `PJRT_CopyToDeviceStream_AddChunk` (`PJRT_Chunk`, `32` bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PJRT_Chunk {
    /// Pointer to chunk data bytes.
    pub data: *mut std::ffi::c_void,
    /// Size of chunk in bytes.
    pub size: usize,
    /// Optional deleter callback (`void (*)(void* data, void* deleter_arg)`).
    pub deleter: Option<unsafe extern "C" fn(*mut std::ffi::c_void, *mut std::ffi::c_void)>,
    /// Optional deleter user argument.
    pub deleter_arg: *mut std::ffi::c_void,
}

/// Multi-host process status descriptor (`PJRT_ProcessInfo`, `32` bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PJRT_ProcessInfo {
    /// Size of this struct (`32`).
    pub struct_size: usize,
    /// Task index.
    pub task_id: i32,
    /// Process state discriminant.
    pub state: i32,
    /// Incarnation ID.
    pub incarnation_id: u64,
    /// Error code (`i32`) and pad (`i32`).
    pub error_code: i64,
}

/// Selects the minimum valid PJRT `struct_size` given an optional `LIBTPU_PJRT_API_MINOR_VERSION` value.
///
/// Per the `OpenXLA` PJRT C ABI backward-compatibility contract, a `v0.119` plugin accepts
/// older minor-version `struct_size`s (`>= legacy_size`) by default unless strict `>= 119`
/// validation is explicitly requested via `LIBTPU_PJRT_API_MINOR_VERSION`.
///
/// # Arguments
///
/// * `minor_env` - Optional string value of `LIBTPU_PJRT_API_MINOR_VERSION`.
/// * `default_size` - Strict PJRT `v0.119` minimum struct byte size.
/// * `legacy_size` - Backward-compatible `OpenXLA` (`< v0.119`) minimum struct byte size.
#[must_use]
pub(crate) fn select_min_struct_size(
    minor_env: Option<&str>,
    default_size: usize,
    legacy_size: usize,
) -> usize {
    match minor_env.and_then(|s| s.parse::<i32>().ok()) {
        Some(v) if v >= 119 => default_size,
        _ => legacy_size,
    }
}

/// Trait implemented by every `PJRT_*_Args` C ABI struct providing its exact minimum valid
/// `struct_size` (`PJRT_STRUCT_SIZE(type, last_field)`) as disassembled from `libtpu.so`.
pub trait PjrtArgsStruct: Sized {
    /// Minimum valid `struct_size` in strict `v0.119` mode (`LIBTPU_PJRT_API_MINOR_VERSION=119`).
    const MIN_STRUCT_SIZE: usize = size_of::<Self>();

    /// Backward-compatible minimum valid `struct_size` across earlier `OpenXLA` PJRT minor versions.
    const LEGACY_MIN_STRUCT_SIZE: usize = Self::MIN_STRUCT_SIZE;

    /// Returns the number of bytes safe to copy back to caller memory when `actual_size < size_of::<Self>()`.
    ///
    /// # Arguments
    ///
    /// * `actual_size` - Validated `struct_size` byte count supplied by the caller.
    #[must_use]
    fn writeback_size(actual_size: usize) -> usize {
        actual_size.min(size_of::<Self>())
    }

    /// Returns the active minimum `struct_size` according to `LIBTPU_PJRT_API_MINOR_VERSION`.
    #[must_use]
    fn effective_min_struct_size() -> usize {
        select_min_struct_size(
            std::env::var("LIBTPU_PJRT_API_MINOR_VERSION")
                .ok()
                .as_deref(),
            Self::MIN_STRUCT_SIZE,
            Self::LEGACY_MIN_STRUCT_SIZE,
        )
    }
}

#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    //! Unit tests for `PJRT_LoadedExecutable` construction with null device pointers.

    use super::*;
    use libtpu_core::config::TpuInitConfig;
    use libtpu_core::error::LibTpuResult;

    /// Verifies `PJRT_LoadedExecutable::new` maps null `PJRT_Device` pointers to null default memories.
    ///
    /// # Errors
    ///
    /// Returns `LibTpuError` if compiling the minimal test program fails.
    #[test]
    fn test_pjrt_loaded_executable_new_null_device_ptr() -> LibTpuResult<()> {
        let client = PjrtCoreClient::from_simulated(&TpuInitConfig::default());
        let mlir = br"module @m { func.func @main(%x: tensor<4xf32>) -> tensor<4xf32> { return %x : tensor<4xf32> } }";
        let core_loaded = client.compile_and_load("mlir", mlir, b"")?;
        let exec_ptr = Box::into_raw(Box::new(PJRT_Executable::new(
            core_loaded.executable.clone(),
        )));
        let loaded = PJRT_LoadedExecutable::new(core_loaded, exec_ptr, vec![std::ptr::null_mut()]);
        assert_eq!(
            loaded.default_memory_ptrs.as_slice(),
            &[std::ptr::null_mut()]
        );
        let loaded_ptr = Box::into_raw(Box::new(loaded));
        // SAFETY: `loaded_ptr` and its `executable_ptr` were allocated via `Box::into_raw` above.
        unsafe {
            crate::rust_ergonomic_api::libtpu_rs_executable_destroy(loaded_ptr);
        }
        Ok(())
    }
}
