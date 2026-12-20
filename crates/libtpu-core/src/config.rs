//! Runtime configuration and `LIBTPU_INIT_ARGS` / environment variable parser.
//!
//! Replicates the flag and environment parsing behavior of `libtpu.so` (`LIBTPU_INIT_ARGS`,
//! `TPU_ACCELERATOR_TYPE`, `TPU_CHIPS_PER_HOST_BOUNDS`, `TPU_HOST_BOUNDS`, `TPU_VISIBLE_DEVICES`,
//! `TPU_PREMAPPED_BUFFER_SIZE`, `MEGASCALE_NUM_SLICES`, and `MEGASCALE_SLICE_ID`).

use crate::error::{LibTpuError, LibTpuResult};
use crate::proto::TpuCompilationEnvironmentProtoExt as _;
use crate::types::{ByteSize, ChipCoordinates, DeviceId, ProcessIndex, TpuGeneration};
use lexopt::Arg;
use parking_lot::Mutex;
use std::collections::BTreeMap;
use std::sync::OnceLock;
use winnow::Parser;
use winnow::ascii::{digit1, multispace0};
use winnow::combinator::delimited;
use winnow::error::ContextError;
use winnow::token::one_of;

/// Parses a 3D mesh coordinate triple (`"2,2,1"`, `"2x2x1"`, or `"2X2X1"`) using `winnow`.
///
/// # Arguments
///
/// * `input` - Mutable input string slice reference for `winnow`.
///
/// # Errors
///
/// Returns a `winnow` [`ContextError`] if the input does not match three unsigned integers.
fn winnow_parse_bounds_triple(input: &mut &str) -> Result<(u32, u32, u32), ContextError> {
    (
        delimited(multispace0, digit1.try_map(str::parse::<u32>), multispace0),
        one_of([',', 'x', 'X']),
        delimited(multispace0, digit1.try_map(str::parse::<u32>), multispace0),
        one_of([',', 'x', 'X']),
        delimited(multispace0, digit1.try_map(str::parse::<u32>), multispace0),
    )
        .map(|(x, _, y, _, z)| (x, y, z))
        .parse_next(input)
}

/// Process-wide global [`TpuInitConfig`] synchronized across `TfTpu_Initialize`,
/// `SetGlobalTPUArrayOp_DoWork`, `PJRT_Client_Create`, and `libtpu.set_init_args`.
static GLOBAL_INIT_CONFIG: OnceLock<Mutex<TpuInitConfig>> = OnceLock::new();

/// Returns a reference to the process-wide [`Mutex<TpuInitConfig>`].
fn global_config_mutex() -> &'static Mutex<TpuInitConfig> {
    GLOBAL_INIT_CONFIG.get_or_init(|| Mutex::new(TpuInitConfig::default()))
}

/// Returns a cloned snapshot of the current process-wide [`TpuInitConfig`].
#[must_use]
pub fn global_init_config() -> TpuInitConfig {
    global_config_mutex().lock().clone()
}

/// Replaces the process-wide [`TpuInitConfig`].
///
/// # Arguments
///
/// * `config` - New configuration state to install globally.
pub fn set_global_init_config(config: TpuInitConfig) {
    *global_config_mutex().lock() = config;
}

/// Reentrant test lock serializing process-wide [`GLOBAL_INIT_CONFIG`] mutations across unit tests.
#[cfg(test)]
pub(crate) static GLOBAL_CONFIG_TEST_LOCK: parking_lot::ReentrantMutex<()> =
    parking_lot::ReentrantMutex::new(());

/// Overlays `env_map` onto a cloned snapshot of [`global_init_config`], probing `sysfs_pci_dir`
/// for physical Google Cloud TPU (`0x1ae0`) devices when global defaults are active.
///
/// # Arguments
///
/// * `env_map` - Key-value map of environment variables (`TPU_*`, `MEGASCALE_*`, `LIBTPU_INIT_ARGS`).
/// * `sysfs_pci_dir` - Optional path to `/sys/bus/pci/devices` for hardware auto-discovery.
///
/// # Errors
///
/// Returns [`LibTpuError::InvalidArgument`] if any environment variable or flag is malformed.
pub fn effective_init_config_from_env_and_sysfs(
    env_map: &BTreeMap<String, String>,
    sysfs_pci_dir: Option<&std::path::Path>,
) -> LibTpuResult<TpuInitConfig> {
    let mut cfg = global_init_config();
    let default_cfg = TpuInitConfig::default();
    if let Some(sysfs) = sysfs_pci_dir
        && cfg.generation == default_cfg.generation
        && cfg.chips_per_host_bounds == default_cfg.chips_per_host_bounds
        && cfg.host_bounds == default_cfg.host_bounds
    {
        cfg.apply_sysfs_hardware_defaults(sysfs);
    }
    cfg.apply_env_map(env_map)?;
    Ok(cfg)
}

/// Overlays `env_map` onto a cloned snapshot of [`global_init_config`].
///
/// # Arguments
///
/// * `env_map` - Key-value map of environment variables (`TPU_*`, `MEGASCALE_*`, `LIBTPU_INIT_ARGS`).
///
/// # Errors
///
/// Returns [`LibTpuError::InvalidArgument`] if any environment variable or flag is malformed.
pub fn effective_init_config_from_env_map(
    env_map: &BTreeMap<String, String>,
) -> LibTpuResult<TpuInitConfig> {
    effective_init_config_from_env_and_sysfs(env_map, None)
}

/// Returns the effective [`TpuInitConfig`] for the current process.
///
/// Auto-probes `/sys/bus/pci/devices` when global defaults are unmodified and overlays
/// `std::env::vars()` onto [`global_init_config`].
///
/// # Errors
///
/// Returns [`LibTpuError::InvalidArgument`] if any process environment variable or `LIBTPU_INIT_ARGS` flag is malformed.
pub fn effective_global_init_config() -> LibTpuResult<TpuInitConfig> {
    let env_map: BTreeMap<String, String> = std::env::vars().collect();
    effective_init_config_from_env_and_sysfs(
        &env_map,
        Some(std::path::Path::new("/sys/bus/pci/devices")),
    )
}

/// Overlays `env_map` and optional `sysfs_pci_dir` onto [`global_init_config`], falling back to
/// [`global_init_config`] if `env_map` contains malformed flags.
///
/// # Arguments
///
/// * `env_map` - Key-value map of environment variables (`TPU_*`, `MEGASCALE_*`, `LIBTPU_INIT_ARGS`).
/// * `sysfs_pci_dir` - Optional path to `/sys/bus/pci/devices` for hardware auto-discovery.
#[must_use]
pub fn resolved_init_config_from_env_and_sysfs(
    env_map: &BTreeMap<String, String>,
    sysfs_pci_dir: Option<&std::path::Path>,
) -> TpuInitConfig {
    effective_init_config_from_env_and_sysfs(env_map, sysfs_pci_dir)
        .unwrap_or_else(|_| global_init_config())
}

/// Returns [`effective_global_init_config`], falling back to [`global_init_config`] if process
/// environment variables contain malformed flags.
#[must_use]
pub fn resolved_global_init_config() -> TpuInitConfig {
    let env_map: BTreeMap<String, String> = std::env::vars().collect();
    resolved_init_config_from_env_and_sysfs(
        &env_map,
        Some(std::path::Path::new("/sys/bus/pci/devices")),
    )
}

/// Applies CLI flag tokens to the process-wide [`TpuInitConfig`] (`TfTpu_Initialize`).
///
/// # Arguments
///
/// * `args` - Slice of flag strings.
///
/// # Errors
///
/// Returns [`LibTpuError::InvalidArgument`] if any flag token is malformed.
pub fn apply_global_cli_args(args: &[String]) -> LibTpuResult<()> {
    let joined = args.join(" ");
    let mut current = global_init_config();
    current.apply_init_args(&joined)?;
    set_global_init_config(current);
    Ok(())
}

/// Hardware ASIC dispatch policy configured by `--xla_tpu_hw_dispatch={false,true,auto}` (`HardwareDispatchMode`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum HardwareDispatchMode {
    /// Disable physical BAR2 `TensorCore` doorbell dispatch (`--xla_tpu_hw_dispatch=false`).
    ForceDisable,
    /// Automatically enable physical ASIC dispatch whenever `AsicSequencerBringUpMachine`
    /// confirms `sequencer_ready == true` (`--xla_tpu_hw_dispatch=auto`, default).
    #[default]
    Auto,
    /// Unconditionally route `execute_program` through `submit_physical_asic_program` (`--xla_tpu_hw_dispatch=true`).
    ForceEnable,
}

/// Target execution hardware selection policy configured via
/// `--tpu_driver_mode={hardware,auto,simulated}` and `LIBTPU_REQUIRE_REAL_HARDWARE=1`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum TpuExecutionTargetMode {
    /// Strictly require physical Google Cloud TPU `PCIe` (`0x1ae0`) silicon with zero
    /// `VirtualVfioGasketDevice` or host-CPU emulation fallback (`--tpu_driver_mode=hardware`
    /// or `LIBTPU_REQUIRE_REAL_HARDWARE=1`).
    PhysicalSiliconStrict,
    /// Attach to physical `PCIe` (`0x1ae0`) silicon when character devices are present, or
    /// fall back to the offline architectural emulator on non-TPU hosts (`--tpu_driver_mode=auto`).
    #[default]
    PhysicalSiliconOrOfflineEmulator,
    /// Strictly run on the deterministic offline virtual emulator without probing host
    /// `PCIe` / `VFIO` / `Gasket` character devices (`--tpu_driver_mode=simulated`).
    VirtualEmulatorOnly,
}

impl TpuExecutionTargetMode {
    /// Parses a `--tpu_driver_mode` token into a [`TpuExecutionTargetMode`].
    ///
    /// # Arguments
    ///
    /// * `raw` - Driver mode string (`"hardware"`, `"auto"`, `"simulated"`, `"vfio"`, `"gasket"`).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::InvalidArgument`] if `raw` is not a recognized driver mode.
    pub fn from_driver_mode_flag(raw: &str) -> LibTpuResult<Self> {
        match raw.trim() {
            "hardware" | "physical" | "strict" => Ok(Self::PhysicalSiliconStrict),
            "auto" | "vfio" | "gasket" => Ok(Self::PhysicalSiliconOrOfflineEmulator),
            "simulated" | "emulator" => Ok(Self::VirtualEmulatorOnly),
            other => Err(LibTpuError::InvalidArgument {
                parameter: "tpu_driver_mode",
                reason: format!(
                    "Expected 'hardware', 'auto', 'simulated', 'vfio', or 'gasket', got '{other}'"
                ),
            }),
        }
    }

    /// Returns the canonical diagnostic string label for this [`TpuExecutionTargetMode`].
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::PhysicalSiliconStrict => "PhysicalSiliconStrict",
            Self::PhysicalSiliconOrOfflineEmulator => "PhysicalSiliconOrOfflineEmulator",
            Self::VirtualEmulatorOnly => "VirtualEmulatorOnly",
        }
    }
}

/// Runtime execution backend provenance reported by [`crate::hal::TpuHal::execution_backend_provenance`]
/// and `libtpu_rs_query_execution_backend`.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ExecutionBackendProvenance {
    /// Bound directly to physical Google Cloud TPU `PCIe` (`0x1ae0`) silicon via Linux
    /// `VFIO` (`0x3B`) or `Gasket` (`0xDC`) character devices (`1`).
    PhysicalTpuSilicon = 1,
    /// Bound to the offline software emulator (`SimulatedTpuHal` or `VirtualVfioGasketDevice`) (`2`).
    VirtualEmulator = 2,
}

impl ExecutionBackendProvenance {
    /// Returns the 8-bit FFI discriminant (`1` = `PhysicalTpuSilicon`, `2` = `VirtualEmulator`).
    #[must_use]
    pub const fn as_raw(self) -> u8 {
        self as u8
    }

    /// Decodes an 8-bit FFI discriminant into an [`ExecutionBackendProvenance`].
    ///
    /// # Arguments
    ///
    /// * `raw` - Raw byte discriminant (`1` or `2`).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::InvalidArgument`] if `raw` is not `1` or `2`.
    pub fn from_raw(raw: u8) -> LibTpuResult<Self> {
        match raw {
            1 => Ok(Self::PhysicalTpuSilicon),
            2 => Ok(Self::VirtualEmulator),
            other => Err(LibTpuError::InvalidArgument {
                parameter: "execution_backend_provenance",
                reason: format!("Unknown execution backend provenance code {other}"),
            }),
        }
    }

    /// Returns the canonical diagnostic identifier (`"PhysicalTpuSilicon"` or `"VirtualEmulator"`).
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::PhysicalTpuSilicon => "PhysicalTpuSilicon",
            Self::VirtualEmulator => "VirtualEmulator",
        }
    }

    /// Returns `true` when bound directly to physical Cloud TPU silicon (`PhysicalTpuSilicon`).
    #[must_use]
    pub const fn is_physical_silicon(self) -> bool {
        matches!(self, Self::PhysicalTpuSilicon)
    }
}

/// Strongly-typed runtime configuration for initializing a TPU driver or PJRT client.
#[derive(Debug, Clone)]
pub struct TpuInitConfig {
    /// Target TPU hardware architecture generation.
    pub generation: TpuGeneration,
    /// 3D bounds `(x, y, z)` of chips per host.
    pub chips_per_host_bounds: ChipCoordinates,
    /// 3D bounds `(x, y, z)` of hosts in the TPU pod slice.
    pub host_bounds: ChipCoordinates,
    /// Optional explicit allowlist of visible device IDs.
    pub visible_devices: Option<Vec<DeviceId>>,
    /// Premapped DMA host bounce buffer size in bytes.
    pub premapped_buffer_size: ByteSize,
    /// Process index of the current worker in a multi-host slice.
    pub process_index: ProcessIndex,
    /// Total number of slices in a Megascale multi-slice workload.
    pub megascale_num_slices: u32,
    /// Current slice identifier in a Megascale workload.
    pub megascale_slice_id: u32,
    /// Whether asynchronous HBM allocations are enabled.
    pub allow_async_allocations: bool,
    /// Scoped VMEM limit in KiB (`--xla_tpu_scoped_vmem_limit_kib`).
    pub xla_tpu_scoped_vmem_limit_kib: u64,
    /// Additional parsed `--xla_tpu_*` and `--tpu_*` key-value flags from `LIBTPU_INIT_ARGS`.
    pub extra_flags: BTreeMap<String, String>,
}

impl Default for TpuInitConfig {
    fn default() -> Self {
        Self {
            generation: TpuGeneration::V5e,
            chips_per_host_bounds: ChipCoordinates::new(2, 2, 1),
            host_bounds: ChipCoordinates::new(1, 1, 1),
            visible_devices: None,
            premapped_buffer_size: ByteSize(64 * 1024 * 1024),
            process_index: ProcessIndex(0),
            megascale_num_slices: 1,
            megascale_slice_id: 0,
            allow_async_allocations: true,
            xla_tpu_scoped_vmem_limit_kib: 16384,
            extra_flags: BTreeMap::new(),
        }
    }
}

impl TpuInitConfig {
    /// Parses a 3D coordinate bound string such as `"2,2,1"` or `"2x2x1"` using `winnow`.
    ///
    /// # Arguments
    ///
    /// * `raw` - String representation of 3 positive integers separated by `,` or `x`.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::InvalidArgument`] if the string does not contain 3 positive integers.
    pub fn parse_bounds(raw: &str) -> LibTpuResult<ChipCoordinates> {
        let (x, y, z) = winnow_parse_bounds_triple.parse(raw.trim()).map_err(|_| {
            LibTpuError::InvalidArgument {
                parameter: "bounds",
                reason: format!("Expected 3 coordinates 'x,y,z', got '{raw}'"),
            }
        })?;
        if x == 0 || y == 0 || z == 0 {
            return Err(LibTpuError::InvalidArgument {
                parameter: "bounds",
                reason: String::from("Mesh bounds must be strictly positive (>= 1)"),
            });
        }
        Ok(ChipCoordinates::new(x, y, z))
    }

    /// Parses a 2D or 3D GCE topology mesh string (`"2x2"`, `"2,2"`, `"2x2x1"`, or `"2,2,1"`),
    /// normalizing 2D `(x, y)` topologies to `(x, y, 1)`.
    ///
    /// # Arguments
    ///
    /// * `raw` - 2D or 3D mesh string separated by `,`, `x`, or `X`.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::InvalidArgument`] if `raw` is not 2 or 3 positive integers.
    pub fn parse_topology_bounds(raw: &str) -> LibTpuResult<ChipCoordinates> {
        let trimmed = raw.trim();
        if let Ok(coords) = Self::parse_bounds(trimmed) {
            return Ok(coords);
        }
        let parts: Vec<&str> = trimmed.split([',', 'x', 'X']).map(str::trim).collect();
        if let [sx, sy] = parts.as_slice()
            && let (Ok(x), Ok(y)) = (sx.parse::<u32>(), sy.parse::<u32>())
            && x > 0
            && y > 0
        {
            return Ok(ChipCoordinates::new(x, y, 1));
        }
        Err(LibTpuError::InvalidArgument {
            parameter: "TOPOLOGY",
            reason: format!("Expected 2D 'x,y' or 3D 'x,y,z' topology, got '{raw}'"),
        })
    }

    /// Probes `sysfs_pci_dir` (`/sys/bus/pci/devices`) for physical Google Cloud TPU (`0x1ae0`)
    /// `PCIe` devices and updates `self.generation` and `self.chips_per_host_bounds` when found.
    ///
    /// # Arguments
    ///
    /// * `sysfs_pci_dir` - Path to `/sys/bus/pci/devices` (or a synthetic test directory).
    pub fn apply_sysfs_hardware_defaults(&mut self, sysfs_pci_dir: &std::path::Path) {
        let discovered = crate::hal::PciDeviceEnumerator::discover_from_sysfs_root(sysfs_pci_dir);
        if let Some(first) = discovered.first() {
            self.generation = first.generation;
            let count = u32::try_from(discovered.len()).unwrap_or(1);
            self.chips_per_host_bounds =
                TpuGeneration::default_single_host_bounds_for_chips(count.max(1));
        }
    }

    /// Parses a whitespace-separated `LIBTPU_INIT_ARGS` string via `lexopt` and applies flags to this config.
    ///
    /// # Arguments
    ///
    /// * `init_args` - Raw CLI flag string (e.g., `"--xla_tpu_allow_async_allocations=false --tpu_generation=v6e"`).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::InvalidArgument`] if any flag is malformed or has an invalid value.
    pub fn apply_init_args(&mut self, init_args: &str) -> LibTpuResult<()> {
        let normalized_tokens: Vec<String> = init_args
            .split_whitespace()
            .map(|tok| {
                if tok.starts_with('-') && !tok.starts_with("--") && tok.len() > 1 {
                    format!("-{tok}")
                } else {
                    String::from(tok)
                }
            })
            .collect();
        let mut parser = lexopt::Parser::from_args(&normalized_tokens);
        while let Ok(Some(arg)) = parser.next() {
            let Arg::Long(raw_key) = arg else {
                return Err(LibTpuError::InvalidArgument {
                    parameter: "LIBTPU_INIT_ARGS",
                    reason: format!("Unexpected positional or short argument '{arg:?}'"),
                });
            };
            let key_owned = String::from(raw_key.trim_start_matches('-'));
            if key_owned.is_empty() {
                return Err(LibTpuError::InvalidArgument {
                    parameter: "LIBTPU_INIT_ARGS",
                    reason: String::from("Empty flag key"),
                });
            }
            let value_os = parser.optional_value();
            let value = value_os
                .as_deref()
                .and_then(|v| v.to_str())
                .unwrap_or("true");
            self.apply_single_init_flag(key_owned, value)?;
        }
        self.validate()
    }

    /// Applies and validates a single `(key, value)` flag parsed from `LIBTPU_INIT_ARGS`.
    ///
    /// # Arguments
    ///
    /// * `key_owned` - Normalized flag name without leading `--`.
    /// * `value` - String value associated with `key_owned`.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::InvalidArgument`] if `value` is malformed or out of range.
    fn apply_single_init_flag(&mut self, key_owned: String, value: &str) -> LibTpuResult<()> {
        match key_owned.as_str() {
            "tpu_generation" | "xla_tpu_generation" | "tpu_version" => {
                self.generation = TpuGeneration::from_name(value)?;
            }
            "xla_tpu_allow_async_allocations" | "tpu_allow_async_allocations" => {
                self.allow_async_allocations = match value {
                    "true" | "1" => true,
                    "false" | "0" => false,
                    _ => {
                        return Err(LibTpuError::InvalidArgument {
                            parameter: "xla_tpu_allow_async_allocations",
                            reason: format!("Expected boolean, got '{value}'"),
                        });
                    }
                };
            }
            "xla_tpu_scoped_vmem_limit_kib" => {
                let kib = value
                    .parse::<u64>()
                    .map_err(|_| LibTpuError::InvalidArgument {
                        parameter: "xla_tpu_scoped_vmem_limit_kib",
                        reason: format!("Expected u64 KiB limit, got '{value}'"),
                    })?;
                if kib == 0 || kib > 16_777_216 {
                    return Err(LibTpuError::InvalidArgument {
                        parameter: "xla_tpu_scoped_vmem_limit_kib",
                        reason: format!("Scoped VMEM limit {kib} KiB out of range (1..=16777216)"),
                    });
                }
                self.xla_tpu_scoped_vmem_limit_kib = kib;
            }
            "megascale_num_slices" => {
                let slices = value
                    .parse::<u32>()
                    .map_err(|_| LibTpuError::InvalidArgument {
                        parameter: "megascale_num_slices",
                        reason: format!("Expected positive u32 slice count, got '{value}'"),
                    })?;
                if slices == 0 {
                    return Err(LibTpuError::InvalidArgument {
                        parameter: "megascale_num_slices",
                        reason: String::from("megascale_num_slices must be >= 1"),
                    });
                }
                self.megascale_num_slices = slices;
            }
            "megascale_slice_id" => {
                self.megascale_slice_id =
                    value
                        .parse::<u32>()
                        .map_err(|_| LibTpuError::InvalidArgument {
                            parameter: "megascale_slice_id",
                            reason: format!("Expected u32 slice ID, got '{value}'"),
                        })?;
            }
            "process_index" => {
                let pid = value
                    .parse::<i32>()
                    .map_err(|_| LibTpuError::InvalidArgument {
                        parameter: "process_index",
                        reason: format!("Expected i32 process index, got '{value}'"),
                    })?;
                self.process_index = ProcessIndex(pid);
            }
            "tpu_chips_per_host_bounds" | "chips_per_host" => {
                self.chips_per_host_bounds = Self::parse_bounds(value)?;
            }
            "tpu_host_bounds" | "host_bounds" => {
                self.host_bounds = Self::parse_bounds(value)?;
            }
            _ => {
                Self::validate_known_flag(&key_owned, value)?;
                self.extra_flags.insert(key_owned, String::from(value));
            }
        }
        Ok(())
    }

    /// Validates a `TpuCompilationEnvironmentProto` (`xla_tpu_*`) or `megascale_*` flag against its
    /// schema wire type and legal range constraints.
    ///
    /// # Arguments
    ///
    /// * `key` - Normalized flag name without leading `--`.
    /// * `value` - Raw string value supplied to the flag.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::InvalidArgument`] if `value` violates the flag's type or range.
    pub fn validate_known_flag(key: &str, value: &str) -> LibTpuResult<()> {
        if let Some(spec) =
            crate::proto::TpuCompilationEnvironmentProto::lookup_jellyfish_field_spec(key)
        {
            match spec.wire_type {
                "bool" if !matches!(value, "true" | "false" | "1" | "0") => {
                    return Err(LibTpuError::InvalidArgument {
                        parameter: spec.name,
                        reason: format!("Expected boolean for '{}', got '{value}'", spec.name),
                    });
                }
                "auto_bool" if !matches!(value, "true" | "false" | "1" | "0" | "auto") => {
                    return Err(LibTpuError::InvalidArgument {
                        parameter: spec.name,
                        reason: format!(
                            "Expected boolean or 'auto' for '{}', got '{value}'",
                            spec.name
                        ),
                    });
                }
                "auto_u32" if value != "auto" && value.parse::<u32>().is_err() => {
                    return Err(LibTpuError::InvalidArgument {
                        parameter: spec.name,
                        reason: format!(
                            "Expected u32 or 'auto' for '{}', got '{value}'",
                            spec.name
                        ),
                    });
                }
                "auto_u64" if value != "auto" && value.parse::<u64>().is_err() => {
                    return Err(LibTpuError::InvalidArgument {
                        parameter: spec.name,
                        reason: format!(
                            "Expected u64 or 'auto' for '{}', got '{value}'",
                            spec.name
                        ),
                    });
                }
                "int32" => {
                    let parsed =
                        value
                            .parse::<i32>()
                            .map_err(|_| LibTpuError::InvalidArgument {
                                parameter: spec.name,
                                reason: format!(
                                    "Expected int32 for '{}', got '{value}'",
                                    spec.name
                                ),
                            })?;
                    if spec.name == "xla_tpu_autotune_level" && !(0..=4).contains(&parsed) {
                        return Err(LibTpuError::InvalidArgument {
                            parameter: spec.name,
                            reason: format!("xla_tpu_autotune_level {parsed} out of range (0..=4)"),
                        });
                    }
                    if spec.name == "xla_tpu_xplane_trace_level" && !(0..=3).contains(&parsed) {
                        return Err(LibTpuError::InvalidArgument {
                            parameter: spec.name,
                            reason: format!(
                                "xla_tpu_xplane_trace_level {parsed} out of range (0..=3)"
                            ),
                        });
                    }
                }
                _ => {}
            }
        } else if key == "megascale_heartbeat_timeout_ms" {
            let ms = value
                .parse::<u64>()
                .map_err(|_| LibTpuError::InvalidArgument {
                    parameter: "megascale_heartbeat_timeout_ms",
                    reason: format!("Expected u64 milliseconds, got '{value}'"),
                })?;
            if ms < 100 {
                return Err(LibTpuError::InvalidArgument {
                    parameter: "megascale_heartbeat_timeout_ms",
                    reason: format!("megascale_heartbeat_timeout_ms {ms} must be >= 100"),
                });
            }
        } else if key == "megascale_dcn_transport" && !matches!(value, "tcp" | "rdma" | "loopback")
        {
            return Err(LibTpuError::InvalidArgument {
                parameter: "megascale_dcn_transport",
                reason: format!("Unsupported MegaScale DCN transport '{value}'"),
            });
        } else if key == "xla_tpu_ici_all_reduce_combine_threshold_bytes"
            && value.parse::<i64>().is_err()
        {
            return Err(LibTpuError::InvalidArgument {
                parameter: "xla_tpu_ici_all_reduce_combine_threshold_bytes",
                reason: format!("Expected int64 bytes, got '{value}'"),
            });
        } else {
            Self::validate_reflected_compilation_env_flag(key, value)?;
        }
        Ok(())
    }

    /// Validates `key = value` against the `prost-reflect` descriptor of `TpuCompilationEnvironment`.
    ///
    /// # Arguments
    ///
    /// * `key` - Stripped CLI flag name without leading `--`.
    /// * `value` - Raw CLI flag string value.
    fn validate_reflected_compilation_env_flag(key: &str, value: &str) -> LibTpuResult<()> {
        for field in crate::proto::global_descriptor_pool()
            .get_message_by_name(
                <crate::proto::TpuCompilationEnvironmentProto as crate::proto::ProtoSchemaMessage>::PROTO_FULL_NAME,
            )
            .into_iter()
            .flat_map(|d| d.fields().collect::<Vec<_>>())
        {
            if field.name() == key {
                match field.kind() {
                    prost_reflect::Kind::Bool
                        if !matches!(value, "true" | "false" | "1" | "0") =>
                    {
                        return Err(LibTpuError::InvalidArgument {
                            parameter: "TpuCompilationEnvironment",
                            reason: format!("Expected boolean for '{key}', got '{value}'"),
                        });
                    }
                    prost_reflect::Kind::Int32 if value.parse::<i32>().is_err() => {
                        return Err(LibTpuError::InvalidArgument {
                            parameter: "TpuCompilationEnvironment",
                            reason: format!("Expected int32 for '{key}', got '{value}'"),
                        });
                    }
                    prost_reflect::Kind::Int64 if value.parse::<i64>().is_err() => {
                        return Err(LibTpuError::InvalidArgument {
                            parameter: "TpuCompilationEnvironment",
                            reason: format!("Expected int64 for '{key}', got '{value}'"),
                        });
                    }
                    _ => {}
                }
            }
        }
        if key == "xla_tpu_hw_dispatch" && !matches!(value, "true" | "false" | "1" | "0" | "auto") {
            return Err(LibTpuError::InvalidArgument {
                parameter: "xla_tpu_hw_dispatch",
                reason: format!(
                    "Expected 'true', 'false', or 'auto' for 'xla_tpu_hw_dispatch', got '{value}'"
                ),
            });
        }
        if key == "xla_tpu_hw_dispatch_timeout_ms" {
            let parsed = value.parse::<u64>().map_err(|_| LibTpuError::InvalidArgument {
                parameter: "xla_tpu_hw_dispatch_timeout_ms",
                reason: format!(
                    "Expected positive integer for 'xla_tpu_hw_dispatch_timeout_ms', got '{value}'"
                ),
            })?;
            if parsed == 0 {
                return Err(LibTpuError::InvalidArgument {
                    parameter: "xla_tpu_hw_dispatch_timeout_ms",
                    reason: String::from("xla_tpu_hw_dispatch_timeout_ms must be >= 1"),
                });
            }
        }
        if key == "tpu_driver_mode" {
            let _ = TpuExecutionTargetMode::from_driver_mode_flag(value)?;
        }
        if key == "tpu_require_real_hardware" && !matches!(value, "true" | "false" | "1" | "0") {
            return Err(LibTpuError::InvalidArgument {
                parameter: "tpu_require_real_hardware",
                reason: format!("Expected boolean for 'tpu_require_real_hardware', got '{value}'"),
            });
        }
        Ok(())
    }

    /// Returns `true` when gated opt-in physical TPU ASIC hardware dispatch
    /// (`--xla_tpu_hw_dispatch=true`) is explicitly forced on this configuration.
    #[must_use]
    pub fn hw_dispatch_enabled(&self) -> bool {
        self.hw_dispatch_mode() == HardwareDispatchMode::ForceEnable
    }

    /// Resolves the [`HardwareDispatchMode`] (`ForceDisable`, `Auto`, or `ForceEnable`) from
    /// `--xla_tpu_hw_dispatch`.
    #[must_use]
    pub fn hw_dispatch_mode(&self) -> HardwareDispatchMode {
        match self
            .extra_flags
            .get("xla_tpu_hw_dispatch")
            .map(String::as_str)
        {
            Some("true" | "1") => HardwareDispatchMode::ForceEnable,
            Some("auto") | None => HardwareDispatchMode::Auto,
            _ => HardwareDispatchMode::ForceDisable,
        }
    }

    /// Returns the configured physical TPU ASIC hardware dispatch poll timeout in milliseconds
    /// (`--xla_tpu_hw_dispatch_timeout_ms`, defaulting to `50` ms).
    #[must_use]
    pub fn hw_dispatch_timeout_ms(&self) -> u64 {
        self.extra_flags
            .get("xla_tpu_hw_dispatch_timeout_ms")
            .and_then(|v| v.parse::<u64>().ok())
            .unwrap_or(50)
            .max(1)
    }

    /// Resolves the [`crate::compiler::AutotuneLevel`] (`0`, `1`, or `2`) configured via
    /// `--xla_tpu_autotune_level` (defaulting to [`crate::compiler::AutotuneLevel::Level0Analytical`]).
    #[must_use]
    pub fn autotune_level(&self) -> crate::compiler::AutotuneLevel {
        let raw = self
            .extra_flags
            .get("xla_tpu_autotune_level")
            .and_then(|v| v.parse::<i32>().ok())
            .unwrap_or(0);
        crate::compiler::AutotuneLevel::from_i32(raw)
    }

    /// Returns `true` when `--xla_tpu_disable_dead_output_elision=true` (or `1`) is active,
    /// forcing raw full-matrix contractions without [`crate::compiler::SlicedDiagonalDotPass`] elision.
    #[must_use]
    pub fn disable_dead_output_elision(&self) -> bool {
        self.extra_flags
            .get("xla_tpu_disable_dead_output_elision")
            .is_some_and(|v| matches!(v.trim(), "true" | "1"))
    }

    /// Returns an optional explicit `--xla_tpu_host_gemm_threads` string override for [`crate::hal::emulator::GemmWorkerPool`].
    #[must_use]
    pub fn host_gemm_threads_override(&self) -> Option<&str> {
        self.extra_flags
            .get("xla_tpu_host_gemm_threads")
            .map(String::as_str)
    }

    /// Returns `true` when `LIBTPU_REQUIRE_REAL_HARDWARE=1` (or `--tpu_require_real_hardware=true`)
    /// is explicitly set on this configuration.
    #[must_use]
    pub fn require_real_hardware(&self) -> bool {
        let env_req = self
            .extra_flags
            .get("LIBTPU_REQUIRE_REAL_HARDWARE")
            .is_some_and(|v| matches!(v.trim(), "1" | "true" | "TRUE"));
        let flag_req = self
            .extra_flags
            .get("tpu_require_real_hardware")
            .is_some_and(|v| matches!(v.trim(), "1" | "true"));
        env_req || flag_req
    }

    /// Resolves the [`TpuExecutionTargetMode`] from `--tpu_driver_mode` and
    /// `LIBTPU_REQUIRE_REAL_HARDWARE`.
    #[must_use]
    pub fn execution_target_mode(&self) -> TpuExecutionTargetMode {
        let raw_driver_mode = self
            .extra_flags
            .get("tpu_driver_mode")
            .or_else(|| self.extra_flags.get("--tpu_driver_mode"))
            .map(String::as_str);
        if self.require_real_hardware() {
            return TpuExecutionTargetMode::PhysicalSiliconStrict;
        }
        raw_driver_mode.map_or(
            TpuExecutionTargetMode::PhysicalSiliconOrOfflineEmulator,
            |raw| {
                TpuExecutionTargetMode::from_driver_mode_flag(raw)
                    .unwrap_or(TpuExecutionTargetMode::PhysicalSiliconOrOfflineEmulator)
            },
        )
    }

    /// Validates cross-field invariants on this [`TpuInitConfig`] (`megascale_slice_id < megascale_num_slices`,
    /// positive `premapped_buffer_size`, and valid `xla_tpu_scoped_vmem_limit_kib`).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::InvalidArgument`] if any invariant is violated.
    pub fn validate(&self) -> LibTpuResult<()> {
        if self.megascale_num_slices == 0 {
            return Err(LibTpuError::InvalidArgument {
                parameter: "megascale_num_slices",
                reason: String::from("megascale_num_slices must be >= 1"),
            });
        }
        if self.megascale_slice_id >= self.megascale_num_slices {
            return Err(LibTpuError::InvalidArgument {
                parameter: "megascale_slice_id",
                reason: format!(
                    "megascale_slice_id ({}) must be < megascale_num_slices ({})",
                    self.megascale_slice_id, self.megascale_num_slices
                ),
            });
        }
        if self.premapped_buffer_size.0 > 0 && self.premapped_buffer_size.0 < 4096 {
            return Err(LibTpuError::InvalidArgument {
                parameter: "premapped_buffer_size",
                reason: format!(
                    "premapped_buffer_size ({}) must be 0 (disabled) or >= 4096 bytes",
                    self.premapped_buffer_size.0
                ),
            });
        }
        let explicit_sim = self
            .extra_flags
            .get("tpu_driver_mode")
            .or_else(|| self.extra_flags.get("--tpu_driver_mode"))
            .is_some_and(|v| matches!(v.trim(), "simulated" | "emulator"));
        if self.require_real_hardware() && explicit_sim {
            return Err(LibTpuError::InvalidArgument {
                parameter: "LIBTPU_REQUIRE_REAL_HARDWARE",
                reason: String::from(
                    "LIBTPU_REQUIRE_REAL_HARDWARE=1 conflicts with --tpu_driver_mode=simulated",
                ),
            });
        }
        Ok(())
    }

    /// Exports this [`TpuInitConfig`] into a wire-compatible [`crate::proto::TpuCompilationEnvironmentProto`].
    #[must_use]
    pub fn to_compilation_environment_proto(&self) -> crate::proto::TpuCompilationEnvironmentProto {
        let mut env = crate::proto::TpuCompilationEnvironmentProto {
            xla_tpu_scoped_vmem_limit_kib: Some(
                i64::try_from(self.xla_tpu_scoped_vmem_limit_kib).unwrap_or(16384),
            ),
            ..crate::proto::TpuCompilationEnvironmentProto::default()
        };
        for (k, v) in &self.extra_flags {
            env.set_field_from_str(k, v);
        }
        env
    }

    /// Validates and applies a [`crate::proto::TpuCompilationEnvironmentProto`] onto this [`TpuInitConfig`].
    ///
    /// # Arguments
    ///
    /// * `env` - Decoded `TpuCompilationEnvironmentProto` message.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::InvalidArgument`] if `env` contains out-of-range limits or levels.
    pub fn apply_compilation_environment_proto(
        &mut self,
        env: &crate::proto::TpuCompilationEnvironmentProto,
    ) -> LibTpuResult<()> {
        if let Some(vmem_kib) = env.xla_tpu_scoped_vmem_limit_kib {
            if !(0..=16_777_216).contains(&vmem_kib) {
                return Err(LibTpuError::InvalidArgument {
                    parameter: "xla_tpu_scoped_vmem_limit_kib",
                    reason: format!("Invalid scoped VMEM limit {vmem_kib} KiB"),
                });
            }
            if vmem_kib > 0 {
                self.xla_tpu_scoped_vmem_limit_kib = u64::try_from(vmem_kib).unwrap_or(16384);
            }
        }
        env.apply_to_init_config(self);
        if let Some(custom_kv) = &env.xla_tpu_scoped_vmem_limit_sweep_profile_path {
            for token in custom_kv.split(';') {
                let trimmed = token.trim();
                if !trimmed.is_empty() && trimmed.starts_with("--") {
                    self.apply_init_args(trimmed)?;
                }
            }
        }
        Ok(())
    }

    /// Applies GCE `tpu-env` accelerator and mesh topology keys (`TPU_ACCELERATOR_TYPE`,
    /// `CHIPS_PER_HOST_BOUNDS`, `HOST_BOUNDS`, and `TOPOLOGY`) onto `self`.
    ///
    /// # Arguments
    ///
    /// * `env_map` - Key-value map of environment variables.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::InvalidArgument`] if any generation or bounds variable is malformed.
    fn apply_gce_topology_env(&mut self, env_map: &BTreeMap<String, String>) -> LibTpuResult<()> {
        let has_explicit_chip_bounds = env_map.contains_key("TPU_CHIPS_PER_HOST_BOUNDS")
            || env_map.contains_key("CHIPS_PER_HOST_BOUNDS");
        let has_explicit_host_bounds = env_map.contains_key("TPU_HOST_BOUNDS")
            || env_map.contains_key("TPU_PROCESS_BOUNDS")
            || env_map.contains_key("HOST_BOUNDS");
        if let Some(accel) = env_map.get("TPU_ACCELERATOR_TYPE") {
            self.generation = TpuGeneration::from_name(accel)?;
            if !has_explicit_chip_bounds
                && !has_explicit_host_bounds
                && let Some(slice_chips) = TpuGeneration::parse_accelerator_slice_chips(accel)
                && slice_chips <= 8
            {
                self.chips_per_host_bounds =
                    TpuGeneration::default_single_host_bounds_for_chips(slice_chips);
            }
        }
        for chip_key in ["CHIPS_PER_HOST_BOUNDS", "TPU_CHIPS_PER_HOST_BOUNDS"] {
            if let Some(chip_bounds) = env_map.get(chip_key) {
                self.chips_per_host_bounds = Self::parse_bounds(chip_bounds)?;
            }
        }
        for host_key in ["HOST_BOUNDS", "TPU_HOST_BOUNDS", "TPU_PROCESS_BOUNDS"] {
            if let Some(host_bounds) = env_map.get(host_key) {
                self.host_bounds = Self::parse_bounds(host_bounds)?;
            }
        }
        if !has_explicit_chip_bounds
            && self.host_bounds == ChipCoordinates::new(1, 1, 1)
            && let Some(topo_raw) = env_map
                .get("TOPOLOGY")
                .or_else(|| env_map.get("TPU_TOPOLOGY"))
        {
            self.chips_per_host_bounds = Self::parse_topology_bounds(topo_raw)?;
        }
        Ok(())
    }

    /// Overlays environment variables (`TPU_*`, `MEGASCALE_*`, `LIBTPU_INIT_ARGS`) onto `self`.
    ///
    /// # Arguments
    ///
    /// * `env_map` - Key-value map of environment variables.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::InvalidArgument`] if any environment variable contains invalid data.
    #[allow(clippy::too_many_lines)]
    pub fn apply_env_map(&mut self, env_map: &BTreeMap<String, String>) -> LibTpuResult<()> {
        self.apply_gce_topology_env(env_map)?;
        if let Some(worker_id) = env_map.get("TPU_WORKER_ID") {
            let wid =
                worker_id
                    .trim()
                    .parse::<i32>()
                    .map_err(|_| LibTpuError::InvalidArgument {
                        parameter: "TPU_WORKER_ID",
                        reason: format!("Invalid worker ID '{worker_id}'"),
                    })?;
            self.process_index = ProcessIndex(wid);
        }
        for passthrough_key in [
            "TPU_LIBRARY_PATH",
            "TPU_PROCESS_ADDRESSES",
            "TPU_PROCESS_PORT",
            "TPU_WORKER_HOSTNAMES",
            "TPU_SKIP_MDS_QUERY",
            "TPU_TOPOLOGY",
            "TPU_TOPOLOGY_WRAP",
            "TPU_MESH_CONTROLLER_ADDRESS",
            "TPU_MESH_CONTROLLER_PORT",
            "TPU_STDERR_LOG_LEVEL",
            "TPU_MIN_LOG_LEVEL",
            "LIBTPU_CHECKPOINTING_ENABLED",
            "TPU_RUNTIME_METRICS_PORTS",
        ] {
            if let Some(val) = env_map.get(passthrough_key) {
                self.extra_flags
                    .insert(String::from(passthrough_key), val.clone());
            }
        }
        if let Some(vis) = env_map.get("TPU_VISIBLE_DEVICES") {
            let mut ids = Vec::new();
            for item in vis.split(',') {
                let trimmed = item.trim();
                if !trimmed.is_empty() {
                    let parsed =
                        trimmed
                            .parse::<u32>()
                            .map_err(|_| LibTpuError::InvalidArgument {
                                parameter: "TPU_VISIBLE_DEVICES",
                                reason: format!("Invalid device ID '{item}'"),
                            })?;
                    ids.push(DeviceId(parsed));
                }
            }
            self.visible_devices = Some(ids);
        }
        if let Some(premap) = env_map.get("TPU_PREMAPPED_BUFFER_SIZE") {
            let bytes =
                premap
                    .trim()
                    .parse::<usize>()
                    .map_err(|_| LibTpuError::InvalidArgument {
                        parameter: "TPU_PREMAPPED_BUFFER_SIZE",
                        reason: format!("Invalid byte size '{premap}'"),
                    })?;
            self.premapped_buffer_size = ByteSize(bytes);
        }
        if let Some(part_cnt) = env_map.get("TPU_PREMAPPED_BUFFER_PARTITION_COUNT") {
            let cnt = part_cnt
                .trim()
                .parse::<u32>()
                .map_err(|_| LibTpuError::InvalidArgument {
                    parameter: "TPU_PREMAPPED_BUFFER_PARTITION_COUNT",
                    reason: format!("Invalid partition count '{part_cnt}'"),
                })?;
            if cnt == 0 || cnt > 64 {
                return Err(LibTpuError::InvalidArgument {
                    parameter: "TPU_PREMAPPED_BUFFER_PARTITION_COUNT",
                    reason: format!(
                        "TPU_PREMAPPED_BUFFER_PARTITION_COUNT ({cnt}) must be in 1..=64"
                    ),
                });
            }
            self.extra_flags.insert(
                String::from("TPU_PREMAPPED_BUFFER_PARTITION_COUNT"),
                cnt.to_string(),
            );
        }
        if let Some(thresh) = env_map.get("TPU_PREMAPPED_BUFFER_TRANSFER_THRESHOLD_BYTES") {
            let bytes =
                thresh
                    .trim()
                    .parse::<usize>()
                    .map_err(|_| LibTpuError::InvalidArgument {
                        parameter: "TPU_PREMAPPED_BUFFER_TRANSFER_THRESHOLD_BYTES",
                        reason: format!("Invalid threshold byte size '{thresh}'"),
                    })?;
            if bytes < 4096 {
                return Err(LibTpuError::InvalidArgument {
                    parameter: "TPU_PREMAPPED_BUFFER_TRANSFER_THRESHOLD_BYTES",
                    reason: format!(
                        "TPU_PREMAPPED_BUFFER_TRANSFER_THRESHOLD_BYTES ({bytes}) must be >= 4096"
                    ),
                });
            }
            self.extra_flags.insert(
                String::from("TPU_PREMAPPED_BUFFER_TRANSFER_THRESHOLD_BYTES"),
                bytes.to_string(),
            );
        }
        if let Some(mega) = env_map.get("TPU_MEGACORE") {
            let norm = match mega.trim().to_ascii_lowercase().as_str() {
                "1" | "true" | "megacore" | "megacore_dense" => "true",
                "0" | "false" | "split" | "non_megacore" => "false",
                other => {
                    return Err(LibTpuError::InvalidArgument {
                        parameter: "TPU_MEGACORE",
                        reason: format!(
                            "Expected 'true'/'false'/'megacore'/'split' for TPU_MEGACORE, got '{other}'"
                        ),
                    });
                }
            };
            self.extra_flags
                .insert(String::from("TPU_MEGACORE"), String::from(norm));
        }
        if let Some(slices) = env_map.get("MEGASCALE_NUM_SLICES") {
            let count = slices
                .trim()
                .parse::<u32>()
                .map_err(|_| LibTpuError::InvalidArgument {
                    parameter: "MEGASCALE_NUM_SLICES",
                    reason: format!("Invalid slice count '{slices}'"),
                })?;
            self.megascale_num_slices = count;
        }
        if let Some(slice_id) = env_map.get("MEGASCALE_SLICE_ID") {
            let id = slice_id
                .trim()
                .parse::<u32>()
                .map_err(|_| LibTpuError::InvalidArgument {
                    parameter: "MEGASCALE_SLICE_ID",
                    reason: format!("Invalid slice ID '{slice_id}'"),
                })?;
            self.megascale_slice_id = id;
        }
        if let Some(req_hw) = env_map.get("LIBTPU_REQUIRE_REAL_HARDWARE") {
            let norm = match req_hw.trim() {
                "1" | "true" | "TRUE" => "1",
                "0" | "false" | "FALSE" | "" => "0",
                other => {
                    return Err(LibTpuError::InvalidArgument {
                        parameter: "LIBTPU_REQUIRE_REAL_HARDWARE",
                        reason: format!(
                            "Expected '0', '1', 'true', or 'false' for LIBTPU_REQUIRE_REAL_HARDWARE, got '{other}'"
                        ),
                    });
                }
            };
            self.extra_flags.insert(
                String::from("LIBTPU_REQUIRE_REAL_HARDWARE"),
                String::from(norm),
            );
        }
        if let Some(init_args) = env_map.get("LIBTPU_INIT_ARGS") {
            self.apply_init_args(init_args)?;
        }
        self.validate()
    }

    /// Constructs a [`TpuInitConfig`] from an environment variable key-value map.
    ///
    /// # Arguments
    ///
    /// * `env_map` - Key-value map of environment variables.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::InvalidArgument`] if any environment variable contains invalid data.
    pub fn from_env_map(env_map: &BTreeMap<String, String>) -> LibTpuResult<Self> {
        let mut cfg = Self::default();
        cfg.apply_env_map(env_map)?;
        Ok(cfg)
    }

    /// Returns the total number of hosts in the configured TPU pod slice.
    #[must_use]
    pub const fn total_hosts(&self) -> u32 {
        self.host_bounds.x * self.host_bounds.y * self.host_bounds.z
    }

    /// Returns the number of physical TPU chips per host.
    #[must_use]
    pub const fn chips_per_host(&self) -> u32 {
        self.chips_per_host_bounds.x * self.chips_per_host_bounds.y * self.chips_per_host_bounds.z
    }

    /// Returns the number of NUMA-pinned host hugepage staging partitions configured via
    /// `TPU_PREMAPPED_BUFFER_PARTITION_COUNT` (defaulting to `4`).
    #[must_use]
    pub fn premapped_buffer_partition_count(&self) -> u32 {
        self.extra_flags
            .get("TPU_PREMAPPED_BUFFER_PARTITION_COUNT")
            .and_then(|v| v.parse::<u32>().ok())
            .unwrap_or(4)
            .clamp(1, 64)
    }

    /// Returns the byte threshold above which host transfers switch to zero-copy dynamic IOMMU
    /// pinning (`TPU_PREMAPPED_BUFFER_TRANSFER_THRESHOLD_BYTES`, defaulting to `16 MiB`).
    #[must_use]
    pub fn premapped_buffer_transfer_threshold_bytes(&self) -> ByteSize {
        let bytes = self
            .extra_flags
            .get("TPU_PREMAPPED_BUFFER_TRANSFER_THRESHOLD_BYTES")
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(16 * 1024 * 1024)
            .max(4096);
        ByteSize(bytes)
    }

    /// Returns `true` when unified Megacore / Megachip HBM addressing (`TPU_MEGACORE`) is active
    /// for `self.generation` (defaulting to `true` on `V4`, `V5p`, `V6e`, and `V7x`, and `false`
    /// on split-core `V2`/`V3` and single-core `V4Lite`/`V5e` unless overridden on Megacore SKUs).
    #[must_use]
    pub fn megacore_enabled(&self) -> bool {
        let supports_dual_megacore = matches!(
            self.generation,
            TpuGeneration::V4 | TpuGeneration::V5p | TpuGeneration::V7x
        );
        if !supports_dual_megacore {
            return self.generation == TpuGeneration::V6e;
        }
        self.extra_flags
            .get("TPU_MEGACORE")
            .or_else(|| self.extra_flags.get("xla_tpu_megacore"))
            .is_none_or(|v| !matches!(v.trim(), "false" | "0" | "split" | "non_megacore"))
    }

    /// Returns the per-program physical HBM scratch stack allocation size in bytes configured via
    /// `--xla_tpu_concurrent_program_hbm_stack_size` / `concurrent_program_hbm_stack_size`
    /// (defaulting to `4 MiB` per concurrent slot).
    #[must_use]
    pub fn concurrent_program_hbm_stack_bytes(&self) -> ByteSize {
        let bytes = self
            .extra_flags
            .get("xla_tpu_concurrent_program_hbm_stack_size")
            .or_else(|| self.extra_flags.get("concurrent_program_hbm_stack_size"))
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(4 * 1024 * 1024)
            .max(4096);
        ByteSize(bytes)
    }
}

#[cfg(test)]
#[allow(clippy::cognitive_complexity)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use super::*;

    #[test]
    fn test_parse_bounds_and_init_args() {
        let b = TpuInitConfig::parse_bounds("2,2,1");
        assert!(b.is_ok());
        assert!(TpuInitConfig::parse_bounds("2,2").is_err());
        assert!(TpuInitConfig::parse_bounds("a,2,1").is_err());
        assert!(TpuInitConfig::parse_bounds("2,b,1").is_err());
        assert!(TpuInitConfig::parse_bounds("2,2,c").is_err());
        assert!(TpuInitConfig::parse_bounds("0,2,1").is_err());
        assert!(TpuInitConfig::parse_bounds("2,0,1").is_err());
        assert!(TpuInitConfig::parse_bounds("2,2,0").is_err());

        let mut cfg = TpuInitConfig::default();
        assert_eq!(cfg.total_hosts(), 1);
        assert_eq!(cfg.chips_per_host(), 4);
        assert_ne!(format!("{cfg:?}"), "");
        let cloned = cfg.clone();
        assert_eq!(cloned.chips_per_host(), 4);

        assert!(cfg
            .apply_init_args(
                "--tpu_generation=v6e --xla_tpu_allow_async_allocations=false --xla_tpu_scoped_vmem_limit_kib=32768 --process_index=2 --tpu_chips_per_host_bounds=4x2x1 --tpu_host_bounds=2,1,1 --tpu_driver_mode=vfio --xla_tpu_use_sparse_core=true --xla_tpu_custom_flag"
            )
            .is_ok());
        assert_eq!(cfg.generation, TpuGeneration::V6e);
        assert!(!cfg.allow_async_allocations);
        assert_eq!(cfg.xla_tpu_scoped_vmem_limit_kib, 32768);
        assert_eq!(cfg.process_index, ProcessIndex(2));
        assert_eq!(cfg.chips_per_host(), 8);
        assert_eq!(cfg.total_hosts(), 2);
        assert_eq!(
            cfg.extra_flags
                .get("xla_tpu_custom_flag")
                .map(String::as_str),
            Some("true")
        );

        assert!(
            cfg.apply_init_args("-xla_tpu_allow_async_allocations=1")
                .is_ok()
        );
        assert!(cfg.allow_async_allocations);

        assert!(cfg.apply_init_args("---").is_err());
        assert!(cfg.apply_init_args("-").is_err());
        assert!(cfg.apply_init_args("-- positional").is_err());
        assert!(cfg.apply_init_args("positional_token").is_err());
        assert!(cfg.apply_init_args("--=val").is_err());
        assert!(
            cfg.apply_init_args("--xla_tpu_allow_async_allocations=maybe")
                .is_err()
        );
        assert!(
            cfg.apply_init_args("--xla_tpu_scoped_vmem_limit_kib=bad")
                .is_err()
        );
        assert!(cfg.apply_init_args("--process_index=bad").is_err());
        assert!(cfg.apply_init_args("--tpu_generation=invalid").is_err());
        assert!(
            cfg.apply_init_args("--tpu_chips_per_host_bounds=bad")
                .is_err()
        );
        assert!(cfg.apply_init_args("--tpu_host_bounds=bad").is_err());
    }

    #[test]
    fn test_from_env_map() {
        let _cfg_guard = GLOBAL_CONFIG_TEST_LOCK.lock();
        set_global_init_config(TpuInitConfig::default());
        assert!(TpuInitConfig::from_env_map(&BTreeMap::new()).is_ok());
        let mut env = BTreeMap::new();
        env.insert(String::from("TPU_ACCELERATOR_TYPE"), String::from("v4"));
        env.insert(
            String::from("TPU_CHIPS_PER_HOST_BOUNDS"),
            String::from("2,2,1"),
        );
        env.insert(String::from("TPU_HOST_BOUNDS"), String::from("1,2,1"));
        env.insert(
            String::from("TPU_VISIBLE_DEVICES"),
            String::from("0, 1, , 2,"),
        );
        env.insert(
            String::from("TPU_PREMAPPED_BUFFER_SIZE"),
            String::from("1048576"),
        );
        env.insert(String::from("MEGASCALE_NUM_SLICES"), String::from("4"));
        env.insert(String::from("MEGASCALE_SLICE_ID"), String::from("2"));
        env.insert(
            String::from("LIBTPU_INIT_ARGS"),
            String::from("--xla_tpu_flag=val"),
        );
        env.insert(String::from("TPU_WORKER_ID"), String::from("1"));
        env.insert(
            String::from("TPU_WORKER_HOSTNAMES"),
            String::from("worker-0,worker-1"),
        );

        let cfg = TpuInitConfig::from_env_map(&env);
        assert!(cfg.is_ok());
        if let Ok(c) = cfg {
            assert_eq!(c.generation, TpuGeneration::V4);
            assert_eq!(c.total_hosts(), 2);
            assert_eq!(c.process_index, ProcessIndex(1));
            assert_eq!(c.premapped_buffer_size, ByteSize(1_048_576));
            assert_eq!(c.megascale_num_slices, 4);
            assert_eq!(c.megascale_slice_id, 2);
            assert_eq!(c.visible_devices.as_ref().map(Vec::len), Some(3));
        }

        assert!(apply_global_cli_args(&[String::from("--tpu_generation=v6e")]).is_ok());
        assert!(apply_global_cli_args(&[String::from("---")]).is_err());
        assert_eq!(global_init_config().generation, TpuGeneration::V6e);
        set_global_init_config(TpuInitConfig::default());
        assert_eq!(global_init_config().generation, TpuGeneration::V5e);

        let bad_cases = [
            ("TPU_ACCELERATOR_TYPE", "bad"),
            ("TPU_CHIPS_PER_HOST_BOUNDS", "bad"),
            ("TPU_HOST_BOUNDS", "bad"),
            ("TPU_WORKER_ID", "bad"),
            ("TPU_VISIBLE_DEVICES", "0,abc"),
            ("TPU_PREMAPPED_BUFFER_SIZE", "abc"),
            ("MEGASCALE_NUM_SLICES", "abc"),
            ("MEGASCALE_SLICE_ID", "abc"),
            ("LIBTPU_INIT_ARGS", "---"),
        ];
        for (k, v) in bad_cases {
            let mut bad_env = BTreeMap::new();
            bad_env.insert(String::from(k), String::from(v));
            assert!(TpuInitConfig::from_env_map(&bad_env).is_err());
            assert!(effective_init_config_from_env_map(&bad_env).is_err());
        }
        let eff_global = effective_global_init_config();
        assert!(eff_global.is_ok());
        assert_eq!(
            Some(resolved_global_init_config().generation),
            eff_global.ok().map(|c| c.generation)
        );
        let mut bad_resolved_env = BTreeMap::new();
        bad_resolved_env.insert(String::from("LIBTPU_INIT_ARGS"), String::from("---"));
        assert_eq!(
            resolved_init_config_from_env_and_sysfs(&bad_resolved_env, None).generation,
            TpuGeneration::V5e
        );
        let mut alias_env = BTreeMap::new();
        alias_env.insert(
            String::from("LIBTPU_INIT_ARGS"),
            String::from("--chips_per_host=1,2,1 --host_bounds=2,1,1"),
        );
        let eff = effective_init_config_from_env_map(&alias_env);
        assert!(eff.is_ok());
        if let Ok(resolved) = eff {
            assert_eq!(
                resolved.chips_per_host_bounds,
                ChipCoordinates::new(1, 2, 1)
            );
            assert_eq!(resolved.host_bounds, ChipCoordinates::new(2, 1, 1));
        }
    }

    #[test]
    fn test_gce_tpu_env_and_sysfs_auto_discovery() {
        // GCE `tpu-env` 2D/3D `TOPOLOGY`, `CHIPS_PER_HOST_BOUNDS`, `HOST_BOUNDS`, and `v6e-1`/`v6e-4`/`v6e-16`
        assert_eq!(
            TpuInitConfig::parse_topology_bounds("2x2").ok(),
            Some(ChipCoordinates::new(2, 2, 1))
        );
        assert_eq!(
            TpuInitConfig::parse_topology_bounds("2,2,1").ok(),
            Some(ChipCoordinates::new(2, 2, 1))
        );
        assert!(TpuInitConfig::parse_topology_bounds("0x2").is_err());
        assert!(TpuInitConfig::parse_topology_bounds("2x0").is_err());
        assert!(TpuInitConfig::parse_topology_bounds("bad").is_err());
        assert!(TpuInitConfig::parse_topology_bounds("2,bad").is_err());

        let mut gce_single = BTreeMap::new();
        gce_single.insert(
            String::from("TPU_ACCELERATOR_TYPE"),
            String::from("ct6e-standard-1t"),
        );
        if let Ok(c) = TpuInitConfig::from_env_map(&gce_single) {
            assert_eq!(c.generation, TpuGeneration::V6e);
            assert_eq!(c.chips_per_host_bounds, ChipCoordinates::new(1, 1, 1));
        } else {
            assert_eq!(1, 0);
        }

        let mut gce_multihost = BTreeMap::new();
        gce_multihost.insert(String::from("TPU_ACCELERATOR_TYPE"), String::from("v6e-16"));
        gce_multihost.insert(String::from("CHIPS_PER_HOST_BOUNDS"), String::from("2,2,1"));
        gce_multihost.insert(String::from("HOST_BOUNDS"), String::from("2,2,1"));
        if let Ok(c) = TpuInitConfig::from_env_map(&gce_multihost) {
            assert_eq!(c.generation, TpuGeneration::V6e);
            assert_eq!(c.chips_per_host_bounds, ChipCoordinates::new(2, 2, 1));
            assert_eq!(c.host_bounds, ChipCoordinates::new(2, 2, 1));
        } else {
            assert_eq!(1, 0);
        }

        let mut gce_topo = BTreeMap::new();
        gce_topo.insert(String::from("TPU_ACCELERATOR_TYPE"), String::from("v6e"));
        gce_topo.insert(String::from("TOPOLOGY"), String::from("2x4"));
        if let Ok(c) = TpuInitConfig::from_env_map(&gce_topo) {
            assert_eq!(c.chips_per_host_bounds, ChipCoordinates::new(2, 4, 1));
        } else {
            assert_eq!(1, 0);
        }
        let mut bad_topo = BTreeMap::new();
        bad_topo.insert(String::from("TOPOLOGY"), String::from("bad_topo"));
        assert!(TpuInitConfig::from_env_map(&bad_topo).is_err());

        let mut proc_bounds_and_topo = BTreeMap::new();
        proc_bounds_and_topo.insert(String::from("TPU_ACCELERATOR_TYPE"), String::from("v6e-8"));
        proc_bounds_and_topo.insert(String::from("TPU_PROCESS_BOUNDS"), String::from("2,1,1"));
        proc_bounds_and_topo.insert(String::from("TOPOLOGY"), String::from("2x4"));
        assert!(TpuInitConfig::from_env_map(&proc_bounds_and_topo).is_ok());

        let mut pod_16_only = BTreeMap::new();
        pod_16_only.insert(String::from("TPU_ACCELERATOR_TYPE"), String::from("v6e-16"));
        if let Ok(c) = TpuInitConfig::from_env_map(&pod_16_only) {
            assert_eq!(c.generation, TpuGeneration::V6e);
            assert_eq!(c.chips_per_host_bounds, ChipCoordinates::new(2, 2, 1));
        }
    }

    #[test]
    fn test_sysfs_auto_discovery_and_overrides() {
        let _cfg_guard = GLOBAL_CONFIG_TEST_LOCK.lock();
        // Synthetic Linux `sysfs` auto-detection (`0x1ae0:0x006f` x 2 -> `V6e`, `(2, 1, 1)`)
        let tmp_sysfs =
            std::env::temp_dir().join(format!("libtpu_cfg_sysfs_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp_sysfs);
        for slot in ["0000-00-00.0", "0000-00-04.0", "0000-00-05.0"] {
            let dir = tmp_sysfs.join(slot);
            let _ = std::fs::create_dir_all(&dir);
            if slot == "0000-00-00.0" {
                let _ = std::fs::write(dir.join("vendor"), "0x8086\n");
                let _ = std::fs::write(dir.join("device"), "0x1234\n");
            } else {
                let _ = std::fs::write(dir.join("vendor"), "0x1ae0\n");
                let _ = std::fs::write(dir.join("device"), "0x006f\n");
            }
        }
        set_global_init_config(TpuInitConfig::default());
        let probed = effective_init_config_from_env_and_sysfs(&BTreeMap::new(), Some(&tmp_sysfs));
        assert!(probed.is_ok());
        if let Ok(c) = probed {
            assert_eq!(c.generation, TpuGeneration::V6e);
            assert_eq!(c.chips_per_host_bounds, ChipCoordinates::new(2, 1, 1));
        }

        set_global_init_config(TpuInitConfig {
            generation: TpuGeneration::V4,
            ..TpuInitConfig::default()
        });
        assert_eq!(
            effective_init_config_from_env_and_sysfs(&BTreeMap::new(), Some(&tmp_sysfs))
                .ok()
                .map(|c| c.generation),
            Some(TpuGeneration::V4)
        );
        set_global_init_config(TpuInitConfig {
            chips_per_host_bounds: ChipCoordinates::new(1, 1, 1),
            ..TpuInitConfig::default()
        });
        assert_eq!(
            effective_init_config_from_env_and_sysfs(&BTreeMap::new(), Some(&tmp_sysfs))
                .ok()
                .map(|c| c.chips_per_host_bounds),
            Some(ChipCoordinates::new(1, 1, 1))
        );
        set_global_init_config(TpuInitConfig {
            host_bounds: ChipCoordinates::new(2, 2, 1),
            ..TpuInitConfig::default()
        });
        assert_eq!(
            effective_init_config_from_env_and_sysfs(&BTreeMap::new(), Some(&tmp_sysfs))
                .ok()
                .map(|c| c.host_bounds),
            Some(ChipCoordinates::new(2, 2, 1))
        );
        set_global_init_config(TpuInitConfig::default());

        let mut empty_cfg = TpuInitConfig::default();
        empty_cfg.apply_sysfs_hardware_defaults(&tmp_sysfs.join("nonexistent"));
        assert_eq!(empty_cfg.generation, TpuGeneration::V5e);
        let _ = std::fs::remove_dir_all(&tmp_sysfs);
    }

    #[test]
    fn test_compilation_env_and_megascale_validation() {
        let mut vcfg = TpuInitConfig::default();
        assert!(
            vcfg.apply_init_args(
                "--megascale_num_slices=4 --megascale_slice_id=2 \
                 --xla_tpu_use_shardy_partitioner=true --xla_tpu_autotune_level=2 \
                 --xla_tpu_xplane_trace_level=1 --xla_tpu_ici_all_reduce_combine_threshold_bytes=4096 \
                 --xla_tpu_bf16_emission_mode=HIGH --megascale_heartbeat_timeout_ms=500 \
                 --megascale_dcn_transport=tcp"
            )
            .is_ok()
        );
        vcfg.extra_flags
            .insert(String::from("xla_jf_llo_level"), String::from("2"));
        let comp_proto = vcfg.to_compilation_environment_proto();
        assert_eq!(comp_proto.xla_tpu_scoped_vmem_limit_kib, Some(16384));
        assert_eq!(comp_proto.xla_jf_llo_level, Some(2));

        let mut target_cfg = TpuInitConfig::default();
        assert!(
            target_cfg
                .apply_compilation_environment_proto(
                    &crate::proto::TpuCompilationEnvironmentProto {
                        xla_tpu_scoped_vmem_limit_kib: Some(0),
                        xla_tpu_scoped_vmem_limit_sweep_profile_path: Some(String::from(
                            " ;plain_kv=1;--xla_tpu_enable_flash_attention=true;--xla_tpu_autotune_level=3"
                        )),
                        ..crate::proto::TpuCompilationEnvironmentProto::default()
                    }
                )
                .is_ok()
        );
        assert!(
            target_cfg
                .apply_compilation_environment_proto(
                    &crate::proto::TpuCompilationEnvironmentProto {
                        xla_tpu_scoped_vmem_limit_kib: Some(32768),
                        ..crate::proto::TpuCompilationEnvironmentProto::default()
                    }
                )
                .is_ok()
        );
        assert_eq!(target_cfg.xla_tpu_scoped_vmem_limit_kib, 32768);
        assert!(
            target_cfg
                .apply_compilation_environment_proto(
                    &crate::proto::TpuCompilationEnvironmentProto::default()
                )
                .is_ok()
        );
        assert!(
            target_cfg
                .apply_compilation_environment_proto(
                    &crate::proto::TpuCompilationEnvironmentProto {
                        xla_tpu_scoped_vmem_limit_kib: Some(-1),
                        ..crate::proto::TpuCompilationEnvironmentProto::default()
                    }
                )
                .is_err()
        );
        assert!(
            target_cfg
                .apply_compilation_environment_proto(
                    &crate::proto::TpuCompilationEnvironmentProto {
                        xla_tpu_scoped_vmem_limit_kib: Some(99_999_999),
                        ..crate::proto::TpuCompilationEnvironmentProto::default()
                    }
                )
                .is_err()
        );
        assert!(
            target_cfg
                .apply_compilation_environment_proto(
                    &crate::proto::TpuCompilationEnvironmentProto {
                        xla_tpu_scoped_vmem_limit_sweep_profile_path: Some(String::from(
                            "--xla_tpu_autotune_level=9"
                        )),
                        ..crate::proto::TpuCompilationEnvironmentProto::default()
                    }
                )
                .is_err()
        );
        assert!(
            vcfg.apply_init_args(
                "--xla_tpu_autotune_phase_ordering=true \
                 --xla_jf_llo_level=1 \
                 --xla_tpu_cross_module_net_router_ring_limit=8 \
                 --xla_vf_vmem_use_ior_algorithm=fast"
            )
            .is_ok()
        );
    }

    #[test]
    fn test_compilation_env_invalid_flag_rejection() {
        for invalid_flag in [
            "--xla_tpu_scoped_vmem_limit_kib=0",
            "--xla_tpu_scoped_vmem_limit_kib=99999999",
            "--megascale_num_slices=0",
            "--megascale_num_slices=abc",
            "--megascale_slice_id=abc",
            "--megascale_num_slices=2 --megascale_slice_id=2",
            "--xla_tpu_use_shardy_partitioner=maybe",
            "--xla_tpu_autotune_level=abc",
            "--xla_tpu_autotune_level=9",
            "--xla_tpu_xplane_trace_level=9",
            "--xla_tpu_ici_all_reduce_combine_threshold_bytes=abc",
            "--xla_tpu_autotune_phase_ordering=bad",
            "--xla_jf_llo_level=bad",
            "--xla_tpu_cross_module_net_router_ring_limit=bad",
            "--megascale_heartbeat_timeout_ms=abc",
            "--megascale_heartbeat_timeout_ms=10",
            "--megascale_dcn_transport=udp",
            "--xla_tpu_hw_dispatch=maybe",
            "--xla_tpu_hw_dispatch_timeout_ms=abc",
            "--xla_tpu_hw_dispatch_timeout_ms=0",
        ] {
            let mut tmp = TpuInitConfig::default();
            assert!(
                tmp.apply_init_args(invalid_flag).is_err(),
                "Expected error for {invalid_flag}"
            );
        }
        let mut hw_cfg = TpuInitConfig::default();
        assert_eq!(HardwareDispatchMode::default(), HardwareDispatchMode::Auto);
        assert_ne!(format!("{:?}", HardwareDispatchMode::Auto), "");
        assert_eq!(
            [HardwareDispatchMode::Auto].to_vec().first().copied(),
            Some(HardwareDispatchMode::Auto)
        );
        assert!(!hw_cfg.hw_dispatch_enabled());
        assert_eq!(hw_cfg.hw_dispatch_mode(), HardwareDispatchMode::Auto);
        assert_eq!(hw_cfg.hw_dispatch_timeout_ms(), 50);
        assert!(
            hw_cfg
                .apply_init_args("--xla_tpu_hw_dispatch=true --xla_tpu_hw_dispatch_timeout_ms=125")
                .is_ok()
        );
        assert!(hw_cfg.hw_dispatch_enabled());
        assert_eq!(hw_cfg.hw_dispatch_mode(), HardwareDispatchMode::ForceEnable);
        assert_eq!(hw_cfg.hw_dispatch_timeout_ms(), 125);
        assert!(hw_cfg.apply_init_args("--xla_tpu_hw_dispatch=1").is_ok());
        assert_eq!(hw_cfg.hw_dispatch_mode(), HardwareDispatchMode::ForceEnable);
        assert!(hw_cfg.apply_init_args("--xla_tpu_hw_dispatch=auto").is_ok());
        assert!(!hw_cfg.hw_dispatch_enabled());
        assert_eq!(hw_cfg.hw_dispatch_mode(), HardwareDispatchMode::Auto);
        assert!(
            hw_cfg
                .apply_init_args("--xla_tpu_hw_dispatch=false")
                .is_ok()
        );
        assert_eq!(
            hw_cfg.hw_dispatch_mode(),
            HardwareDispatchMode::ForceDisable
        );
        assert!(hw_cfg.apply_init_args("--xla_tpu_hw_dispatch=0").is_ok());
        assert_eq!(
            hw_cfg.hw_dispatch_mode(),
            HardwareDispatchMode::ForceDisable
        );
        let mut zero_slices = TpuInitConfig {
            megascale_num_slices: 0,
            ..TpuInitConfig::default()
        };
        assert!(zero_slices.validate().is_err());
        zero_slices.megascale_num_slices = 1;
        zero_slices.premapped_buffer_size = ByteSize(128);
        assert!(zero_slices.validate().is_err());
        zero_slices.premapped_buffer_size = ByteSize(0);
        assert!(zero_slices.validate().is_ok());
    }

    #[test]
    fn test_0_0_54_compilation_env_auto_flags() {
        let mut cfg_054 = TpuInitConfig::default();
        assert!(
            cfg_054
                .apply_init_args(
                    "--xla_tpu_enable_one_hot_dot_to_gather=true \
                     --xla_tpu_one_hot_dot_to_gather_min_num_classes=16 \
                     --xla_tpu_enable_sc_tc_pipelining_debug_logs=auto \
                     --xla_tpu_enable_gather_subgraph_pipelining=false \
                     --xla_sc_enable_dma_send_sync_flag_tracker=1 \
                     --xla_tpu_sparse_core_all_to_all_max_rdma_size_kib=512 \
                     --xla_tpu_sparse_core_all_to_all_max_concurrent_dmas=auto \
                     --xla_tpu_num_sparse_cores_for_copy_offloading=2 \
                     --xla_tpu_sparse_core_all_to_all_max_rdma_size_kib=auto"
                )
                .is_ok()
        );
        assert!(
            cfg_054
                .apply_init_args("--xla_tpu_enable_one_hot_dot_to_gather=bad_bool")
                .is_err()
        );
        assert!(
            cfg_054
                .apply_init_args("--xla_tpu_one_hot_dot_to_gather_min_num_classes=-5")
                .is_err()
        );
        assert!(
            cfg_054
                .apply_init_args("--xla_tpu_sparse_core_all_to_all_max_rdma_size_kib=not_u64")
                .is_err()
        );
        assert!(!cfg_054.disable_dead_output_elision());
        assert_eq!(cfg_054.host_gemm_threads_override(), None);
        assert!(
            cfg_054
                .apply_init_args(
                    "--xla_tpu_disable_dead_output_elision=true --xla_tpu_host_gemm_threads=16"
                )
                .is_ok()
        );
        assert!(cfg_054.disable_dead_output_elision());
        assert_eq!(cfg_054.host_gemm_threads_override(), Some("16"));
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn test_execution_target_mode_and_provenance() {
        assert_eq!(
            TpuExecutionTargetMode::default(),
            TpuExecutionTargetMode::PhysicalSiliconOrOfflineEmulator
        );
        assert_eq!(
            TpuExecutionTargetMode::PhysicalSiliconStrict.as_str(),
            "PhysicalSiliconStrict"
        );
        assert_eq!(
            TpuExecutionTargetMode::PhysicalSiliconOrOfflineEmulator.as_str(),
            "PhysicalSiliconOrOfflineEmulator"
        );
        assert_eq!(
            TpuExecutionTargetMode::VirtualEmulatorOnly.as_str(),
            "VirtualEmulatorOnly"
        );
        assert_eq!(
            TpuExecutionTargetMode::from_driver_mode_flag("hardware"),
            Ok(TpuExecutionTargetMode::PhysicalSiliconStrict)
        );
        assert_eq!(
            TpuExecutionTargetMode::from_driver_mode_flag("auto"),
            Ok(TpuExecutionTargetMode::PhysicalSiliconOrOfflineEmulator)
        );
        assert_eq!(
            TpuExecutionTargetMode::from_driver_mode_flag("simulated"),
            Ok(TpuExecutionTargetMode::VirtualEmulatorOnly)
        );
        assert!(TpuExecutionTargetMode::from_driver_mode_flag("bogus").is_err());

        assert_eq!(ExecutionBackendProvenance::PhysicalTpuSilicon.as_raw(), 1);
        assert_eq!(ExecutionBackendProvenance::VirtualEmulator.as_raw(), 2);
        assert_eq!(
            ExecutionBackendProvenance::from_raw(1),
            Ok(ExecutionBackendProvenance::PhysicalTpuSilicon)
        );
        assert_eq!(
            ExecutionBackendProvenance::from_raw(2),
            Ok(ExecutionBackendProvenance::VirtualEmulator)
        );
        assert!(ExecutionBackendProvenance::from_raw(99).is_err());
        assert_eq!(
            ExecutionBackendProvenance::PhysicalTpuSilicon.as_str(),
            "PhysicalTpuSilicon"
        );
        assert_eq!(
            ExecutionBackendProvenance::VirtualEmulator.as_str(),
            "VirtualEmulator"
        );
        assert!(ExecutionBackendProvenance::PhysicalTpuSilicon.is_physical_silicon());
        assert!(!ExecutionBackendProvenance::VirtualEmulator.is_physical_silicon());

        let mut cfg = TpuInitConfig::default();
        assert!(!cfg.require_real_hardware());
        assert_eq!(
            cfg.execution_target_mode(),
            TpuExecutionTargetMode::PhysicalSiliconOrOfflineEmulator
        );

        assert!(cfg.apply_init_args("--tpu_driver_mode=hardware").is_ok());
        assert_eq!(
            cfg.execution_target_mode(),
            TpuExecutionTargetMode::PhysicalSiliconStrict
        );
        assert!(cfg.apply_init_args("--tpu_driver_mode=simulated").is_ok());
        assert_eq!(
            cfg.execution_target_mode(),
            TpuExecutionTargetMode::VirtualEmulatorOnly
        );
        assert!(cfg.apply_init_args("--tpu_driver_mode=auto").is_ok());
        assert_eq!(
            cfg.execution_target_mode(),
            TpuExecutionTargetMode::PhysicalSiliconOrOfflineEmulator
        );
        assert!(cfg.apply_init_args("--tpu_driver_mode=unknown").is_err());
        assert!(
            cfg.apply_init_args("--tpu_require_real_hardware=maybe")
                .is_err()
        );
        assert!(
            cfg.apply_init_args("--tpu_require_real_hardware=true")
                .is_ok()
        );
        assert!(cfg.require_real_hardware());
        assert_eq!(
            cfg.execution_target_mode(),
            TpuExecutionTargetMode::PhysicalSiliconStrict
        );
        assert!(cfg.apply_init_args("--tpu_driver_mode=simulated").is_err());

        let mut env_ok = BTreeMap::new();
        env_ok.insert(
            String::from("LIBTPU_REQUIRE_REAL_HARDWARE"),
            String::from("1"),
        );
        let cfg_env = TpuInitConfig::from_env_map(&env_ok);
        assert!(cfg_env.is_ok());
        if let Ok(c) = cfg_env {
            assert!(c.require_real_hardware());
            assert_eq!(
                c.execution_target_mode(),
                TpuExecutionTargetMode::PhysicalSiliconStrict
            );
        }

        let mut env_off = BTreeMap::new();
        env_off.insert(
            String::from("LIBTPU_REQUIRE_REAL_HARDWARE"),
            String::from("false"),
        );
        assert!(TpuInitConfig::from_env_map(&env_off).is_ok());

        let mut env_bad = BTreeMap::new();
        env_bad.insert(
            String::from("LIBTPU_REQUIRE_REAL_HARDWARE"),
            String::from("invalid_val"),
        );
        assert!(TpuInitConfig::from_env_map(&env_bad).is_err());

        // Phase 4: `TPU_PREMAPPED_BUFFER_PARTITION_COUNT`, `TPU_PREMAPPED_BUFFER_TRANSFER_THRESHOLD_BYTES`,
        // `TPU_MEGACORE`, and `concurrent_program_hbm_stack_bytes`
        let mut p4_env = BTreeMap::new();
        p4_env.insert(
            String::from("TPU_PREMAPPED_BUFFER_PARTITION_COUNT"),
            String::from("8"),
        );
        p4_env.insert(
            String::from("TPU_PREMAPPED_BUFFER_TRANSFER_THRESHOLD_BYTES"),
            String::from("8388608"),
        );
        p4_env.insert(String::from("TPU_MEGACORE"), String::from("megacore"));
        let mut p4_cfg = TpuInitConfig::from_env_map(&p4_env).unwrap_or_default();
        p4_cfg.generation = TpuGeneration::V5p;
        assert_eq!(p4_cfg.premapped_buffer_partition_count(), 8);
        assert_eq!(
            p4_cfg.premapped_buffer_transfer_threshold_bytes(),
            ByteSize(8_388_608)
        );
        assert!(p4_cfg.megacore_enabled());
        assert_eq!(
            p4_cfg.concurrent_program_hbm_stack_bytes(),
            ByteSize(4 * 1024 * 1024)
        );
        p4_cfg.extra_flags.insert(
            String::from("concurrent_program_hbm_stack_size"),
            String::from("8388608"),
        );
        assert_eq!(
            p4_cfg.concurrent_program_hbm_stack_bytes(),
            ByteSize(8_388_608)
        );

        let mut split_env = BTreeMap::new();
        split_env.insert(String::from("TPU_MEGACORE"), String::from("split"));
        let mut split_cfg = TpuInitConfig::from_env_map(&split_env).unwrap_or_default();
        split_cfg.generation = TpuGeneration::V4;
        assert!(!split_cfg.megacore_enabled());
        split_cfg.generation = TpuGeneration::V2;
        assert!(!split_cfg.megacore_enabled());
        split_cfg.generation = TpuGeneration::V6e;
        assert!(split_cfg.megacore_enabled());

        for (bad_k, bad_v) in [
            ("TPU_PREMAPPED_BUFFER_PARTITION_COUNT", "abc"),
            ("TPU_PREMAPPED_BUFFER_PARTITION_COUNT", "0"),
            ("TPU_PREMAPPED_BUFFER_PARTITION_COUNT", "65"),
            ("TPU_PREMAPPED_BUFFER_TRANSFER_THRESHOLD_BYTES", "xyz"),
            ("TPU_PREMAPPED_BUFFER_TRANSFER_THRESHOLD_BYTES", "1024"),
            ("TPU_MEGACORE", "invalid_mode"),
        ] {
            let mut bad_m = BTreeMap::new();
            bad_m.insert(String::from(bad_k), String::from(bad_v));
            assert!(TpuInitConfig::from_env_map(&bad_m).is_err());
        }
    }

    proptest::proptest! {
        #[test]
        fn proptest_bounds_and_init_args(
            x in 1_u32..32,
            y in 1_u32..32,
            z in 1_u32..32,
            flag_val in "[a-zA-Z0-9_]{1,12}"
        ) {
            let comma_str = format!("{x},{y},{z}");
            let x_str = format!("{x}x{y}X{z}");
            proptest::prop_assert_eq!(
                TpuInitConfig::parse_bounds(&comma_str).ok(),
                Some(ChipCoordinates::new(x, y, z))
            );
            proptest::prop_assert_eq!(
                TpuInitConfig::parse_bounds(&x_str).ok(),
                Some(ChipCoordinates::new(x, y, z))
            );
            let mut cfg = TpuInitConfig::default();
            let args = format!("--tpu_chips_per_host_bounds={comma_str} --xla_tpu_custom={flag_val}");
            proptest::prop_assert!(cfg.apply_init_args(&args).is_ok());
            proptest::prop_assert_eq!(cfg.chips_per_host_bounds, ChipCoordinates::new(x, y, z));
        }
    }
}
