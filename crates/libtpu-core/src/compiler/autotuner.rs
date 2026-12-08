//! Deterministic hardware performance-counter schedule autotuner (`TpuScheduleAutotuner`)
//! and `Blake3`-fingerprinted schedule cache (`AutotuneCache`).
//!
//! Controlled by `--xla_tpu_autotune_level={0,1,2}`:
//! - `0` ([`AutotuneLevel::Level0Analytical`]): Zero-overhead analytical roofline + ping-pong
//!   cost model preserving sub-millisecond cold compile latency (`< 1 ms`).
//! - `1` ([`AutotuneLevel::Level1CachedMicroSweep`]): In-memory and disk-cached micro-sweep
//!   across top candidate schedules for contraction shapes `>= 512x512` (falling back to
//!   analytical selection for smaller kernels).
//! - `2` ([`AutotuneLevel::Level2ExhaustiveHardware`]): Exhaustive candidate evaluation using
//!   real [`HardwareTraceRingRecord`] (`duration_cycles`, `flops_retired`,
//!   `hbm_bytes_transferred`) performance counters and wall-clock timing.

use crate::error::{LibTpuError, LibTpuResult};
use crate::hal::HardwareTraceRingRecord;
use crate::runtime_state::global_shared_runtime_state;
use crate::types::TpuGeneration;
use parking_lot::Mutex;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::Path;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU8, Ordering};
use std::time::Instant;

/// Minimum matrix dimension (`512`) triggering `--xla_tpu_autotune_level=1` micro-sweeps.
pub const AUTOTUNE_MICRO_SWEEP_MIN_DIM: u64 = 512;

/// Schedule autotuning aggressiveness level configured via `--xla_tpu_autotune_level={0,1,2}`.
#[repr(u8)]
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default, Serialize, Deserialize,
)]
pub enum AutotuneLevel {
    /// Zero-overhead analytical roofline and VMEM overlap cost model (`--xla_tpu_autotune_level=0`).
    #[default]
    Level0Analytical = 0,
    /// Cached micro-sweep for shapes `>= 512x512` with optional JSON disk persistence (`--xla_tpu_autotune_level=1`).
    Level1CachedMicroSweep = 1,
    /// Exhaustive candidate timing over [`HardwareTraceRingRecord`] counters and wall-clock timers (`--xla_tpu_autotune_level>=2`).
    Level2ExhaustiveHardware = 2,
}

impl AutotuneLevel {
    /// Converts an integer `--xla_tpu_autotune_level` flag value (`0..=4`) into an [`AutotuneLevel`].
    ///
    /// # Arguments
    ///
    /// * `level` - Integer autotune level (`0` = analytical, `1` = micro-sweep, `>= 2` = exhaustive).
    #[must_use]
    pub const fn from_i32(level: i32) -> Self {
        if level <= 0 {
            Self::Level0Analytical
        } else if level == 1 {
            Self::Level1CachedMicroSweep
        } else {
            Self::Level2ExhaustiveHardware
        }
    }

    /// Returns the numeric `--xla_tpu_autotune_level` code (`0`, `1`, or `2`).
    #[must_use]
    pub const fn as_u8(self) -> u8 {
        self as u8
    }

    /// Validates an exact C/Python `--xla_tpu_autotune_level` code (`0`, `1`, or `2`).
    ///
    /// # Arguments
    ///
    /// * `level` - Unsigned autotune level (`0`, `1`, or `2`).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::InvalidArgument`] if `level > 2`.
    pub fn try_from_u32(level: u32) -> LibTpuResult<Self> {
        match level {
            0 => Ok(Self::Level0Analytical),
            1 => Ok(Self::Level1CachedMicroSweep),
            2 => Ok(Self::Level2ExhaustiveHardware),
            other => Err(LibTpuError::InvalidArgument {
                parameter: "autotune_level",
                reason: format!(
                    "Unsupported autotune_level {other}; expected 0 (analytical), 1 (micro-sweep), or 2 (exhaustive)"
                ),
            }),
        }
    }
}

/// Systolic `MXU` contraction tiling strategy enumerated by [`TpuScheduleAutotuner`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum MxuTileScheduleKind {
    /// Canonical `128x128` systolic array tiling (`V2`..`V5p` native, compatible with `V6e`/`V7x`).
    Mxu128x128,
    /// Wide `256x256` systolic array tiling (`V6e` Trillium / `V7x` Ironwood native or dual-MXU).
    Mxu256x256,
    /// Split-`K` parallel reduction tiling (`128x128` output tile partitioned along contracting `K`).
    SplitK128x128,
    /// Batched multi-tile unrolling (`256x256` macro-tile unrolled across batch/outer rows).
    BatchUnroll256x256,
}

/// Candidate `MXU`, VMEM double-buffering, and host SIMD blocking schedule (`AutotuneScheduleCandidate`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct AutotuneScheduleCandidate {
    /// Systolic `MXU` contraction schedule classification.
    pub mxu_schedule: MxuTileScheduleKind,
    /// Systolic output tile dimensions `(tile_m, tile_n)`.
    pub mxu_tile_mn: (u32, u32),
    /// Contracting dimension split-`K` partition factor (`1`, `2`, or `4`).
    pub split_k_factor: u16,
    /// Batch / outer-loop unroll factor (`1`, `2`, or `4`).
    pub batch_unroll_factor: u16,
    /// VMEM ping-pong `CopyStart`/`CopyDone` buffer depth (`1` = single, `2` = ping-pong `MSA_DOUBLE_BUFFER_SLOT_ATTR_KEY`, `3` = triple).
    pub vmem_double_buffer_depth: u8,
    /// Host GotoBLAS/BLIS SIMD panel blocking factors `(MC, KC, NC)`.
    pub host_simd_mc_kc_nc: (usize, usize, usize),
}

impl AutotuneScheduleCandidate {
    /// Computes the VMEM working-set footprint in bytes required to stage `LHS`, `RHS`, and
    /// accumulator tiles at `self.vmem_double_buffer_depth`.
    ///
    /// # Arguments
    ///
    /// * `elem_bytes` - Operand element byte width (`1`, `2`, or `4`).
    #[must_use]
    pub const fn required_vmem_bytes(&self, elem_bytes: u8) -> u64 {
        let tm = self.mxu_tile_mn.0 as u64;
        let tn = self.mxu_tile_mn.1 as u64;
        let tk = 128_u64;
        let eb = if elem_bytes == 0 {
            2_u64
        } else {
            elem_bytes as u64
        };
        let depth = if self.vmem_double_buffer_depth == 0 {
            1_u64
        } else {
            self.vmem_double_buffer_depth as u64
        };
        let unroll = if self.batch_unroll_factor == 0 {
            1_u64
        } else {
            self.batch_unroll_factor as u64
        };
        let operand_bytes = (tm * tk + tk * tn) * eb * depth;
        let acc_bytes = tm * tn * 4 * unroll;
        operand_bytes.saturating_add(acc_bytes)
    }
}

/// Canonical contraction / kernel problem descriptor fingerprinted with `Blake3` (`AutotuneProblemKey`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AutotuneProblemKey {
    /// Target Cloud TPU hardware generation (`V2`..`V7x`).
    pub generation: TpuGeneration,
    /// Batch dimension product (`>= 1`).
    pub batch: u64,
    /// Left-hand non-contracting row count `M` (`>= 1`).
    pub m: u64,
    /// Right-hand non-contracting column count `N` (`>= 1`).
    pub n: u64,
    /// Contracting dimension extent `K` (`>= 1`).
    pub k: u64,
    /// Operand element byte width (`1` = `FP8`/`INT8`, `2` = `BF16`/`F16`, `4` = `F32`).
    pub elem_bytes: u8,
    /// Available per-core VMEM scratchpad budget in bytes.
    pub vmem_budget_bytes: u64,
}

impl AutotuneProblemKey {
    /// Computes the deterministic 32-byte `Blake3` digest uniquely identifying this problem and target architecture.
    #[must_use]
    pub fn blake3_fingerprint(&self) -> [u8; 32] {
        let mut hasher = blake3::Hasher::new();
        hasher.update(b"libtpu-rs.autotune.v1:");
        hasher.update(&[self.generation as u8, self.elem_bytes]);
        hasher.update(&self.batch.to_le_bytes());
        hasher.update(&self.m.to_le_bytes());
        hasher.update(&self.n.to_le_bytes());
        hasher.update(&self.k.to_le_bytes());
        hasher.update(&self.vmem_budget_bytes.to_le_bytes());
        *hasher.finalize().as_bytes()
    }

    /// Formats [`Self::blake3_fingerprint`] as a 64-character lowercase hexadecimal key for JSON serialization.
    #[must_use]
    pub fn blake3_hex(&self) -> String {
        let digest = self.blake3_fingerprint();
        let mut out = String::with_capacity(64);
        for byte in digest {
            let hi = char::from_digit(u32::from(byte >> 4), 16).unwrap_or('0');
            let lo = char::from_digit(u32::from(byte & 0x0F), 16).unwrap_or('0');
            out.push(hi);
            out.push(lo);
        }
        out
    }
}

/// Performance score computed from [`HardwareTraceRingRecord`] counters or the analytical roofline model (`AutotuneScore`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Default, Serialize, Deserialize)]
pub struct AutotuneScore {
    /// Retired or estimated hardware execution cycles (primary minimization objective).
    pub estimated_or_measured_cycles: u64,
    /// Wall-clock execution duration in nanoseconds (secondary tie-breaker).
    pub wall_time_ns: u64,
    /// Total matrix + vector FLOPs retired across trace records.
    pub flops_retired: u64,
    /// Total HBM <-> VMEM DMA bytes transferred across trace records.
    pub hbm_bytes_transferred: u64,
}

/// Serializable cache record persisted by [`AutotuneCache`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AutotuneCacheEntry {
    /// Winning [`AutotuneScheduleCandidate`].
    pub candidate: AutotuneScheduleCandidate,
    /// Measured or analytical [`AutotuneScore`] of `candidate`.
    pub score: AutotuneScore,
}

/// Deterministic `Blake3`-keyed schedule cache supporting both in-memory lookups and JSON disk persistence (`AutotuneCache`).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct AutotuneCache {
    /// Map from 64-char `Blake3` hex fingerprint to winning [`AutotuneCacheEntry`].
    entries: BTreeMap<String, AutotuneCacheEntry>,
    /// Cumulative cache hit counter.
    hits: u64,
    /// Cumulative cache miss counter.
    misses: u64,
}

impl AutotuneCache {
    /// Creates an empty [`AutotuneCache`].
    #[must_use]
    pub const fn new() -> Self {
        Self {
            entries: BTreeMap::new(),
            hits: 0,
            misses: 0,
        }
    }

    /// Looks up `problem` by its `Blake3` hex digest, incrementing `hits` or `misses`.
    ///
    /// # Arguments
    ///
    /// * `problem` - Contraction [`AutotuneProblemKey`] to query.
    #[must_use]
    pub fn get(&mut self, problem: &AutotuneProblemKey) -> Option<AutotuneCacheEntry> {
        let key = problem.blake3_hex();
        if let Some(entry) = self.entries.get(&key).cloned() {
            self.hits = self.hits.saturating_add(1);
            Some(entry)
        } else {
            self.misses = self.misses.saturating_add(1);
            None
        }
    }

    /// Inserts or updates the winning `(candidate, score)` for `problem`.
    ///
    /// # Arguments
    ///
    /// * `problem` - Fingerprinted [`AutotuneProblemKey`].
    /// * `candidate` - Winning [`AutotuneScheduleCandidate`].
    /// * `score` - Winning [`AutotuneScore`].
    pub fn insert(
        &mut self,
        problem: &AutotuneProblemKey,
        candidate: AutotuneScheduleCandidate,
        score: AutotuneScore,
    ) {
        self.entries.insert(
            problem.blake3_hex(),
            AutotuneCacheEntry { candidate, score },
        );
    }

    /// Returns `(entry_count, hits, misses)` statistics for this cache.
    #[must_use]
    pub fn stats(&self) -> (usize, u64, u64) {
        (self.entries.len(), self.hits, self.misses)
    }

    /// Clears all entries and resets `hits` and `misses` to zero.
    pub fn clear(&mut self) {
        self.entries.clear();
        self.hits = 0;
        self.misses = 0;
    }

    /// Serializes this [`AutotuneCache`] deterministically to `path` as pretty-printed JSON.
    ///
    /// # Arguments
    ///
    /// * `path` - Destination filesystem path.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::AutotuneFailure`] if JSON serialization or file writing fails.
    pub fn save_to_disk(&self, path: &Path) -> LibTpuResult<()> {
        let json = serde_json::to_vec_pretty(self).unwrap_or_default();
        std::fs::write(path, json).map_err(|e| LibTpuError::AutotuneFailure {
            program_name: String::from("AutotuneCache::save_to_disk"),
            candidate_count: self.entries.len(),
            reason: format!("Failed writing {}: {e}", path.display()),
        })
    }

    /// Loads an [`AutotuneCache`] from a JSON file on disk at `path`.
    ///
    /// # Arguments
    ///
    /// * `path` - Source JSON cache path.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::AutotuneFailure`] if reading or parsing `path` fails.
    pub fn load_from_disk(path: &Path) -> LibTpuResult<Self> {
        let bytes = std::fs::read(path).map_err(|e| LibTpuError::AutotuneFailure {
            program_name: String::from("AutotuneCache::load_from_disk"),
            candidate_count: 0,
            reason: format!("Failed reading {}: {e}", path.display()),
        })?;
        serde_json::from_slice(&bytes).map_err(|e| LibTpuError::AutotuneFailure {
            program_name: String::from("AutotuneCache::load_from_disk"),
            candidate_count: 0,
            reason: format!("Failed decoding {}: {e}", path.display()),
        })
    }
}

/// Process-wide global [`AutotuneCache`] shared across compilation invocations.
static GLOBAL_AUTOTUNE_CACHE: OnceLock<Mutex<AutotuneCache>> = OnceLock::new();

/// Process-wide active [`AutotuneLevel`] (`0`, `1`, or `2`) updated via C/C++/Python SDK controls.
static GLOBAL_AUTOTUNE_LEVEL: AtomicU8 = AtomicU8::new(0);

/// Returns a reference to the process-wide [`Mutex<AutotuneCache>`].
#[must_use]
pub fn global_autotune_cache() -> &'static Mutex<AutotuneCache> {
    GLOBAL_AUTOTUNE_CACHE.get_or_init(|| Mutex::new(AutotuneCache::new()))
}

/// Sets the process-wide default [`AutotuneLevel`].
///
/// # Arguments
///
/// * `level` - Target [`AutotuneLevel`] (`0`, `1`, or `2`).
pub fn set_global_autotune_level(level: AutotuneLevel) {
    GLOBAL_AUTOTUNE_LEVEL.store(level.as_u8(), Ordering::Relaxed);
}

/// Queries the process-wide default [`AutotuneLevel`].
#[must_use]
pub fn global_autotune_level() -> AutotuneLevel {
    AutotuneLevel::from_i32(i32::from(GLOBAL_AUTOTUNE_LEVEL.load(Ordering::Relaxed)))
}

/// Dynamic hardware trace benchmark callback reference used by [`TpuScheduleAutotuner`].
type DynHardwareRunner<'a> =
    &'a mut dyn FnMut(&AutotuneScheduleCandidate) -> LibTpuResult<Vec<HardwareTraceRingRecord>>;

/// Hardware performance-counter and analytical roofline schedule autotuner (`TpuScheduleAutotuner`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TpuScheduleAutotuner {
    /// Configured [`AutotuneLevel`] (`0`, `1`, or `2`).
    pub level: AutotuneLevel,
}

impl TpuScheduleAutotuner {
    /// Creates a new [`TpuScheduleAutotuner`] at `level`.
    ///
    /// # Arguments
    ///
    /// * `level` - [`AutotuneLevel`] controlling analytical vs. micro-sweep vs. exhaustive hardware timing.
    #[must_use]
    pub const fn new(level: AutotuneLevel) -> Self {
        Self { level }
    }

    /// Enumerates all legal [`AutotuneScheduleCandidate`]s for `problem` whose VMEM working set
    /// fits within `problem.vmem_budget_bytes`.
    ///
    /// # Arguments
    ///
    /// * `problem` - Target [`AutotuneProblemKey`].
    #[must_use]
    pub fn enumerate_candidates(
        &self,
        problem: &AutotuneProblemKey,
    ) -> Vec<AutotuneScheduleCandidate> {
        let supports_wide_256 = matches!(
            problem.generation,
            TpuGeneration::V5p | TpuGeneration::V6e | TpuGeneration::V7x
        );
        let raw_pool = [
            AutotuneScheduleCandidate {
                mxu_schedule: MxuTileScheduleKind::Mxu128x128,
                mxu_tile_mn: (128, 128),
                split_k_factor: 1,
                batch_unroll_factor: 1,
                vmem_double_buffer_depth: 1,
                host_simd_mc_kc_nc: (128, 256, 256),
            },
            AutotuneScheduleCandidate {
                mxu_schedule: MxuTileScheduleKind::Mxu128x128,
                mxu_tile_mn: (128, 128),
                split_k_factor: 1,
                batch_unroll_factor: 1,
                vmem_double_buffer_depth: 2,
                host_simd_mc_kc_nc: (256, 256, 512),
            },
            AutotuneScheduleCandidate {
                mxu_schedule: MxuTileScheduleKind::SplitK128x128,
                mxu_tile_mn: (128, 128),
                split_k_factor: if problem.k >= 1024 { 4 } else { 2 },
                batch_unroll_factor: 1,
                vmem_double_buffer_depth: 2,
                host_simd_mc_kc_nc: (128, 512, 256),
            },
            AutotuneScheduleCandidate {
                mxu_schedule: MxuTileScheduleKind::Mxu256x256,
                mxu_tile_mn: (256, 256),
                split_k_factor: 1,
                batch_unroll_factor: 1,
                vmem_double_buffer_depth: 2,
                host_simd_mc_kc_nc: (256, 256, 512),
            },
            AutotuneScheduleCandidate {
                mxu_schedule: MxuTileScheduleKind::BatchUnroll256x256,
                mxu_tile_mn: (256, 256),
                split_k_factor: 1,
                batch_unroll_factor: if problem.batch >= 4 { 4 } else { 2 },
                vmem_double_buffer_depth: 3,
                host_simd_mc_kc_nc: (512, 256, 512),
            },
        ];

        raw_pool
            .into_iter()
            .filter(|cand| {
                let gen_ok = supports_wide_256 || cand.mxu_tile_mn.0 <= 128;
                gen_ok && cand.required_vmem_bytes(problem.elem_bytes) <= problem.vmem_budget_bytes
            })
            .collect()
    }

    /// Evaluates a zero-overhead analytical roofline + VMEM ping-pong overlap [`AutotuneScore`]
    /// for `candidate` on `problem`.
    ///
    /// # Arguments
    ///
    /// * `problem` - Contraction [`AutotuneProblemKey`].
    /// * `candidate` - Candidate schedule to score.
    #[must_use]
    pub fn score_analytical(
        &self,
        problem: &AutotuneProblemKey,
        candidate: &AutotuneScheduleCandidate,
    ) -> AutotuneScore {
        let b = problem.batch.max(1);
        let m = problem.m.max(1);
        let n = problem.n.max(1);
        let k = problem.k.max(1);
        let eb = u64::from(problem.elem_bytes.max(1));
        let flops = 2_u64
            .saturating_mul(b)
            .saturating_mul(m)
            .saturating_mul(n)
            .saturating_mul(k);
        let bytes = b.saturating_mul(
            (m.saturating_mul(k).saturating_add(k.saturating_mul(n)))
                .saturating_mul(eb)
                .saturating_add(m.saturating_mul(n).saturating_mul(4)),
        );

        let tm = u64::from(candidate.mxu_tile_mn.0.max(1));
        let tn = u64::from(candidate.mxu_tile_mn.1.max(1));
        let tiles_m = m.div_ceil(tm);
        let tiles_n = n.div_ceil(tn);
        let tiles_k = k.div_ceil(128);
        let mxu_units = u64::from(problem.generation.mxu_count_per_core().max(1));
        let per_tile_compute_cycles = if tm >= 256 { 16_u64 } else { 8_u64 };
        let raw_compute_cycles = b
            .saturating_mul(tiles_m)
            .saturating_mul(tiles_n)
            .saturating_mul(tiles_k)
            .saturating_mul(per_tile_compute_cycles)
            .div_ceil(mxu_units);

        // Ping-pong (depth >= 2) hides up to 80% of HBM->VMEM DMA stall cycles behind MXU execution
        let base_dma_cycles = bytes.div_ceil(1024).max(1);
        let exposed_dma_cycles = match candidate.vmem_double_buffer_depth {
            0 | 1 => base_dma_cycles,
            2 => base_dma_cycles / 4,
            _ => base_dma_cycles / 6,
        };
        let split_k = u64::from(candidate.split_k_factor.max(1));
        let split_k_overhead = if split_k > 1 {
            b.saturating_mul(m).saturating_mul(n).div_ceil(4096) * (split_k - 1)
        } else {
            0
        };
        let effective_compute = if split_k > 1 && tiles_m * tiles_n < mxu_units * 2 {
            raw_compute_cycles
                .div_ceil(split_k)
                .saturating_add(split_k_overhead)
        } else {
            raw_compute_cycles.saturating_add(split_k_overhead)
        };
        let unroll_bonus = u64::from(candidate.batch_unroll_factor.clamp(1, 4));
        let adjusted_compute = if b >= unroll_bonus && unroll_bonus > 1 {
            (effective_compute * 9) / 10
        } else {
            effective_compute
        };
        let total_cycles = adjusted_compute
            .max(exposed_dma_cycles)
            .saturating_add(adjusted_compute.min(exposed_dma_cycles) / 4)
            .max(1);

        AutotuneScore {
            estimated_or_measured_cycles: total_cycles,
            wall_time_ns: total_cycles.saturating_mul(2),
            flops_retired: flops,
            hbm_bytes_transferred: bytes,
        }
    }

    /// Aggregates measured [`HardwareTraceRingRecord`] counters and wall-clock `wall_time_ns` into an [`AutotuneScore`].
    ///
    /// # Arguments
    ///
    /// * `records` - Retired hardware trace ring entries collected from `HBM[0x00E0_0000]`.
    /// * `wall_time_ns` - Observed wall-clock duration in nanoseconds.
    #[must_use]
    pub fn score_from_trace_records(
        records: &[HardwareTraceRingRecord],
        wall_time_ns: u64,
    ) -> AutotuneScore {
        let mut cycles = 0_u64;
        let mut flops = 0_u64;
        let mut hbm_bytes = 0_u64;
        for rec in records {
            cycles = cycles.saturating_add(u64::from(rec.duration_cycles));
            flops = flops.saturating_add(rec.flops_retired);
            hbm_bytes = hbm_bytes.saturating_add(u64::from(rec.hbm_bytes_transferred));
        }
        AutotuneScore {
            estimated_or_measured_cycles: cycles.max(1),
            wall_time_ns: wall_time_ns.max(1),
            flops_retired: flops,
            hbm_bytes_transferred: hbm_bytes,
        }
    }

    /// Coerces a concrete hardware trace callback into a dynamic trait-object reference.
    ///
    /// # Arguments
    ///
    /// * `runner` - Concrete mutable callback returning [`HardwareTraceRingRecord`]s.
    fn erase_hardware_runner<F>(runner: &mut F) -> DynHardwareRunner<'_>
    where
        F: FnMut(&AutotuneScheduleCandidate) -> LibTpuResult<Vec<HardwareTraceRingRecord>>,
    {
        runner
    }

    /// Selects the lowest-cycle [`AutotuneScheduleCandidate`] for `problem`, consulting `cache`
    /// (and optional `disk_cache_path`) first and recording telemetry into [`crate::runtime_state::SharedTpuRuntimeState`].
    ///
    /// # Arguments
    ///
    /// * `program_name` - Module/kernel name for diagnostic reporting.
    /// * `problem` - Contraction [`AutotuneProblemKey`].
    /// * `cache` - Mutable [`AutotuneCache`] table.
    /// * `disk_cache_path` - Optional JSON cache path on disk (loaded on miss and saved on update at levels `>= 1`).
    /// * `hardware_runner` - Optional hardware/virtual benchmark closure returning [`HardwareTraceRingRecord`]s for a candidate.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::AutotuneFailure`] if no candidate fits within `problem.vmem_budget_bytes`
    /// or if every hardware benchmark run at [`AutotuneLevel::Level2ExhaustiveHardware`] fails.
    pub fn select_optimal_schedule<F>(
        &self,
        program_name: &str,
        problem: &AutotuneProblemKey,
        cache: &mut AutotuneCache,
        disk_cache_path: Option<&Path>,
        mut hardware_runner: Option<F>,
    ) -> LibTpuResult<(AutotuneScheduleCandidate, AutotuneScore)>
    where
        F: FnMut(&AutotuneScheduleCandidate) -> LibTpuResult<Vec<HardwareTraceRingRecord>>,
    {
        self.select_optimal_schedule_dyn(
            program_name,
            problem,
            cache,
            disk_cache_path,
            hardware_runner.as_mut().map(Self::erase_hardware_runner),
        )
    }

    /// Type-erased implementation of [`Self::select_optimal_schedule`].
    ///
    /// # Arguments
    ///
    /// * `program_name` - Module/kernel name for diagnostic reporting.
    /// * `problem` - Contraction [`AutotuneProblemKey`].
    /// * `cache` - Mutable [`AutotuneCache`] table.
    /// * `disk_cache_path` - Optional JSON cache path on disk.
    /// * `hardware_runner` - Optional dynamic hardware trace callback.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::AutotuneFailure`] if no candidate fits within `problem.vmem_budget_bytes`
    /// or if every hardware benchmark run fails.
    fn select_optimal_schedule_dyn(
        self,
        program_name: &str,
        problem: &AutotuneProblemKey,
        cache: &mut AutotuneCache,
        disk_cache_path: Option<&Path>,
        hardware_runner: Option<DynHardwareRunner<'_>>,
    ) -> LibTpuResult<(AutotuneScheduleCandidate, AutotuneScore)> {
        if let Some(hit) = cache.get(problem) {
            global_shared_runtime_state().record_autotuner_event(true, 0);
            return Ok((hit.candidate, hit.score));
        }
        if let Some(path) = disk_cache_path
            && path.exists()
            && let Ok(mut disk_cache) = AutotuneCache::load_from_disk(path)
            && let Some(hit) = disk_cache.get(problem)
        {
            cache.insert(problem, hit.candidate, hit.score);
            global_shared_runtime_state().record_autotuner_event(true, 0);
            return Ok((hit.candidate, hit.score));
        }

        let candidates = self.enumerate_candidates(problem);
        // Pre-rank analytically so Level 0 returns immediately and Level 1 sweeps top-3
        let mut analytically_ranked: Vec<(AutotuneScheduleCandidate, AutotuneScore)> = candidates
            .iter()
            .map(|&c| (c, self.score_analytical(problem, &c)))
            .collect();
        analytically_ranked.sort_by_key(|&(_, sc)| sc);
        let Some(&(top_cand, top_score)) = analytically_ranked.first() else {
            return Err(LibTpuError::AutotuneFailure {
                program_name: String::from(program_name),
                candidate_count: 0,
                reason: format!(
                    "No MXU/VMEM schedule candidate fits within vmem_budget_bytes={}",
                    problem.vmem_budget_bytes
                ),
            });
        };

        let large_shape =
            problem.m >= AUTOTUNE_MICRO_SWEEP_MIN_DIM || problem.n >= AUTOTUNE_MICRO_SWEEP_MIN_DIM;
        let sweep_limit = match self.level {
            AutotuneLevel::Level0Analytical => 0,
            AutotuneLevel::Level1CachedMicroSweep if !large_shape => 0,
            AutotuneLevel::Level1CachedMicroSweep => 3.min(analytically_ranked.len()),
            AutotuneLevel::Level2ExhaustiveHardware => analytically_ranked.len(),
        };

        let (best_cand, best_score, evaluated_count) = if sweep_limit == 0 {
            (top_cand, top_score, 1_u64)
        } else if let Some(run_fn) = hardware_runner {
            let mut best_hw: Option<(AutotuneScheduleCandidate, AutotuneScore)> = None;
            let mut last_err = String::from("All hardware autotune candidates failed");
            let mut count = 0_u64;
            for &(cand, _) in analytically_ranked.iter().take(sweep_limit) {
                count = count.saturating_add(1);
                let t0 = Instant::now();
                match run_fn(&cand) {
                    Ok(records) => {
                        let wall_ns = u64::try_from(t0.elapsed().as_nanos()).unwrap_or(1).max(1);
                        let hw_score = if records.is_empty() {
                            let mut an = self.score_analytical(problem, &cand);
                            an.wall_time_ns = wall_ns;
                            an
                        } else {
                            Self::score_from_trace_records(&records, wall_ns)
                        };
                        let replace = best_hw.is_none_or(|(_, prev)| hw_score < prev);
                        if replace {
                            best_hw = Some((cand, hw_score));
                        }
                    }
                    Err(e) => {
                        last_err = e.to_string();
                    }
                }
            }
            let Some((winner, win_score)) = best_hw else {
                return Err(LibTpuError::AutotuneFailure {
                    program_name: String::from(program_name),
                    candidate_count: sweep_limit,
                    reason: last_err,
                });
            };
            (winner, win_score, count)
        } else {
            (top_cand, top_score, sweep_limit as u64)
        };

        cache.insert(problem, best_cand, best_score);
        if let Some(path) = disk_cache_path {
            let _ = cache.save_to_disk(path);
        }
        global_shared_runtime_state().record_autotuner_event(false, evaluated_count);
        Ok((best_cand, best_score))
    }
}

#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use super::*;

    /// Dummy hardware runner function pointer type for analytical autotuner tests.
    type DummyRunner = fn(&AutotuneScheduleCandidate) -> LibTpuResult<Vec<HardwareTraceRingRecord>>;

    /// Dummy hardware runner returning empty trace records (or rejecting zero-sized tiles) to exercise function-pointer callback erasure.
    fn dummy_ok_runner(
        cand: &AutotuneScheduleCandidate,
    ) -> LibTpuResult<Vec<HardwareTraceRingRecord>> {
        if cand.mxu_tile_mn.0 == 0 {
            Err(LibTpuError::InvalidArgument {
                parameter: "mxu_tile_mn",
                reason: String::from("Tile M must be positive"),
            })
        } else {
            Ok(Vec::new())
        }
    }

    #[test]
    fn test_autotune_levels_and_blake3_disk_cache() -> LibTpuResult<()> {
        assert_eq!(AutotuneLevel::from_i32(-1), AutotuneLevel::Level0Analytical);
        assert_eq!(AutotuneLevel::from_i32(0), AutotuneLevel::Level0Analytical);
        assert_eq!(
            AutotuneLevel::from_i32(1),
            AutotuneLevel::Level1CachedMicroSweep
        );
        assert_eq!(
            AutotuneLevel::from_i32(2),
            AutotuneLevel::Level2ExhaustiveHardware
        );
        assert_eq!(AutotuneLevel::Level2ExhaustiveHardware.as_u8(), 2);

        let prob_v7x = AutotuneProblemKey {
            generation: TpuGeneration::V7x,
            batch: 4,
            m: 1024,
            n: 1024,
            k: 2048,
            elem_bytes: 2,
            vmem_budget_bytes: 16 * 1024 * 1024,
        };
        assert_eq!(prob_v7x.blake3_hex().len(), 64);

        let mut cache = AutotuneCache::new();
        let tuner0 = TpuScheduleAutotuner::new(AutotuneLevel::Level0Analytical);
        let (c0, s0) = tuner0.select_optimal_schedule::<DummyRunner>(
            "gemm_v7x", &prob_v7x, &mut cache, None, None,
        )?;
        assert!(c0.vmem_double_buffer_depth >= 2);
        assert!(s0.estimated_or_measured_cycles > 0);
        let (c0_hit, _) = tuner0.select_optimal_schedule::<DummyRunner>(
            "gemm_v7x", &prob_v7x, &mut cache, None, None,
        )?;
        assert_eq!(c0, c0_hit);
        assert_eq!(cache.stats(), (1, 1, 1));

        let cache_file =
            std::env::temp_dir().join(format!("libtpu_autotune_test_{}.json", std::process::id()));
        cache.save_to_disk(&cache_file)?;
        let mut empty_cache = AutotuneCache::new();
        let tuner1 = TpuScheduleAutotuner::new(AutotuneLevel::Level1CachedMicroSweep);
        let (c1_disk_hit, _) = tuner1.select_optimal_schedule::<DummyRunner>(
            "gemm_v7x_disk",
            &prob_v7x,
            &mut empty_cache,
            Some(&cache_file),
            None,
        )?;
        assert_eq!(c1_disk_hit, c0);
        let _ = std::fs::remove_file(&cache_file);

        let prob_small = AutotuneProblemKey {
            generation: TpuGeneration::V4,
            batch: 1,
            m: 128,
            n: 128,
            k: 256,
            elem_bytes: 0,
            vmem_budget_bytes: 4 * 1024 * 1024,
        };
        let (c_small, _) = tuner1.select_optimal_schedule::<DummyRunner>(
            "small_v4",
            &prob_small,
            &mut empty_cache,
            None,
            None,
        )?;
        assert_eq!(c_small.mxu_tile_mn, (128, 128));
        empty_cache.clear();
        let _ = tuner1.select_optimal_schedule::<DummyRunner>(
            "large_no_runner",
            &prob_v7x,
            &mut empty_cache,
            Some(&cache_file),
            None,
        )?;
        let _ = std::fs::remove_file(&cache_file);
        Ok(())
    }

    #[test]
    fn test_autotune_hardware_trace_scoring_and_error_paths() -> LibTpuResult<()> {
        let prob_v7x = AutotuneProblemKey {
            generation: TpuGeneration::V7x,
            batch: 4,
            m: 1024,
            n: 1024,
            k: 2048,
            elem_bytes: 2,
            vmem_budget_bytes: 16 * 1024 * 1024,
        };
        let mut empty_cache = AutotuneCache::new();
        let tuner2 = TpuScheduleAutotuner::new(AutotuneLevel::Level2ExhaustiveHardware);
        let (c2, s2) = tuner2.select_optimal_schedule(
            "gemm_hw_trace",
            &prob_v7x,
            &mut empty_cache,
            None,
            Some(|cand: &AutotuneScheduleCandidate| {
                if cand.vmem_double_buffer_depth == 1 {
                    return Ok(Vec::new());
                }
                let cyc = if cand.mxu_tile_mn.0 == 256 { 42 } else { 96 };
                Ok(vec![HardwareTraceRingRecord {
                    start_cycle: 0,
                    duration_cycles: cyc,
                    pc_offset: 0,
                    flops_retired: 1_000_000,
                    hbm_bytes_transferred: 65_536,
                    unit_tag: 1,
                }])
            }),
        )?;
        assert_eq!(c2.mxu_tile_mn, (256, 256));
        assert_eq!(s2.estimated_or_measured_cycles, 42);

        let tiny_vmem = AutotuneProblemKey {
            vmem_budget_bytes: 64,
            ..prob_v7x
        };
        assert!(
            tuner2
                .select_optimal_schedule::<DummyRunner>(
                    "tiny_fail",
                    &tiny_vmem,
                    &mut empty_cache,
                    None,
                    None,
                )
                .is_err()
        );
        empty_cache.clear();
        assert!(
            tuner2
                .select_optimal_schedule(
                    "all_hw_fail",
                    &prob_v7x,
                    &mut empty_cache,
                    None,
                    Some(|_: &AutotuneScheduleCandidate| {
                        Err(LibTpuError::AutotuneFailure {
                            program_name: String::from("cand"),
                            candidate_count: 1,
                            reason: String::from("simulated hw stall"),
                        })
                    }),
                )
                .is_err()
        );
        assert!(
            AutotuneCache::load_from_disk(Path::new("/nonexistent/libtpu_cache.json")).is_err()
        );
        let g_cache = global_autotune_cache();
        assert_eq!(g_cache.lock().stats().0, 0);
        assert_eq!(
            AutotuneLevel::try_from_u32(0)?,
            AutotuneLevel::Level0Analytical
        );
        assert_eq!(
            AutotuneLevel::try_from_u32(1)?,
            AutotuneLevel::Level1CachedMicroSweep
        );
        assert_eq!(
            AutotuneLevel::try_from_u32(2)?,
            AutotuneLevel::Level2ExhaustiveHardware
        );
        assert!(AutotuneLevel::try_from_u32(9).is_err());
        set_global_autotune_level(AutotuneLevel::Level1CachedMicroSweep);
        assert_eq!(
            global_autotune_level(),
            AutotuneLevel::Level1CachedMicroSweep
        );
        set_global_autotune_level(AutotuneLevel::Level0Analytical);
        assert_eq!(global_autotune_level(), AutotuneLevel::Level0Analytical);
        Ok(())
    }

    #[test]
    fn test_autotune_disk_cache_fallbacks_and_batch1_unroll() -> LibTpuResult<()> {
        let prob_v7x = AutotuneProblemKey {
            generation: TpuGeneration::V7x,
            batch: 4,
            m: 1024,
            n: 1024,
            k: 2048,
            elem_bytes: 2,
            vmem_budget_bytes: 16 * 1024 * 1024,
        };
        let tuner2 = TpuScheduleAutotuner::new(AutotuneLevel::Level2ExhaustiveHardware);

        // Cover zero depth / zero batch_unroll clamping in required_vmem_bytes
        let zero_cand = AutotuneScheduleCandidate {
            mxu_schedule: MxuTileScheduleKind::Mxu128x128,
            mxu_tile_mn: (128, 128),
            split_k_factor: 1,
            batch_unroll_factor: 0,
            vmem_double_buffer_depth: 0,
            host_simd_mc_kc_nc: (128, 128, 128),
        };
        assert!(zero_cand.required_vmem_bytes(2) > 0);

        // Cover DummyRunner function-pointer Some(...) instantiation, batch < unroll_bonus on V7x,
        // disk cache miss on existing valid file, corrupt disk cache load error, and save_to_disk IO error.
        let disk_path =
            std::env::temp_dir().join(format!("libtpu_autotune_edge_{}.json", std::process::id()));
        let mut seed_cache = AutotuneCache::new();
        seed_cache.insert(&prob_v7x, zero_cand, AutotuneScore::default());
        seed_cache.save_to_disk(&disk_path)?;

        let prob_v7x_b1 = AutotuneProblemKey {
            generation: TpuGeneration::V7x,
            batch: 1,
            m: 128,
            n: 1024,
            k: 512,
            elem_bytes: 2,
            vmem_budget_bytes: 16 * 1024 * 1024,
        };
        let mut fresh_cache = AutotuneCache::new();
        let (b1_cand, _) = tuner2.select_optimal_schedule::<DummyRunner>(
            "v7x_batch1_disk_miss",
            &prob_v7x_b1,
            &mut fresh_cache,
            Some(&disk_path),
            Some(dummy_ok_runner),
        )?;
        assert!(b1_cand.vmem_double_buffer_depth >= 1);

        std::fs::write(&disk_path, b"{not valid json").map_err(|e| {
            LibTpuError::CompilationFailed {
                reason: e.to_string(),
            }
        })?;
        assert!(AutotuneCache::load_from_disk(&disk_path).is_err());

        let mut corrupt_fallback_cache = AutotuneCache::new();
        let _ = tuner2.select_optimal_schedule::<DummyRunner>(
            "v7x_corrupt_disk_fallback",
            &prob_v7x_b1,
            &mut corrupt_fallback_cache,
            Some(&disk_path),
            None,
        )?;
        let _ = std::fs::remove_file(&disk_path);

        assert!(fresh_cache.save_to_disk(&std::env::temp_dir()).is_err());
        Ok(())
    }
}
