//! Panic-free monotonic clock abstraction (`MonotonicClockPort` / [`MonotonicInstant`]).
//!
//! On native hosts and `WASI` (`wasm32-wasip1` / `wasm32-wasip2`), delegates directly to
//! [`std::time::Instant::now`] unless an explicit clock callback is installed via
//! [`register_wasm_monotonic_clock_fn`]. On bare `wasm32-unknown-unknown` (where
//! `std::time::Instant::now()` panics in `std`), reads the registered lock-free nanosecond
//! callback (e.g. browser `performance.now() * 1e6`) or advances a deterministic lock-free
//! virtual nanosecond counter so elapsed timing and deadlines never panic.

use std::ops::Add;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::time::Duration;

/// Nanosecond monotonic clock callback signature (`fn() -> u64`) injectable by `WebAssembly` hosts.
pub type MonotonicClockCallback = fn() -> u64;

/// Lock-free storage for an optional host-provided [`MonotonicClockCallback`] (`0` when unset).
static REGISTERED_CLOCK_FN_ADDR: AtomicUsize = AtomicUsize::new(0);

/// Deterministic fallback virtual nanosecond counter (`1_000` ns step) used when no host callback
/// is registered on `wasm32-unknown-unknown` or inside deterministic portable clock tests.
static FALLBACK_VIRTUAL_NANOS: AtomicU64 = AtomicU64::new(1_000_000);

/// Registers or clears a lock-free nanosecond [`MonotonicClockCallback`].
///
/// Installing `Some(cb)` causes [`monotonic_clock_nanos_portable`] and [`MonotonicInstant::now`]
/// to sample `cb()` across all targets (including native unit tests and `wasm32-unknown-unknown`).
/// Passing `None` restores default platform clock behavior.
///
/// # Arguments
///
/// * `callback` - Optional nanosecond clock callback (`None` clears any previously registered hook).
pub fn register_wasm_monotonic_clock_fn(callback: Option<MonotonicClockCallback>) {
    let addr = callback.map_or(0_usize, |f| f as usize);
    REGISTERED_CLOCK_FN_ADDR.store(addr, Ordering::Release);
}

/// Reads the currently registered [`MonotonicClockCallback`], if any.
#[must_use]
pub fn registered_wasm_monotonic_clock_fn() -> Option<MonotonicClockCallback> {
    let addr = REGISTERED_CLOCK_FN_ADDR.load(Ordering::Acquire);
    if addr == 0 {
        None
    } else {
        // SAFETY: Non-zero values in `REGISTERED_CLOCK_FN_ADDR` are written exclusively from valid
        // `MonotonicClockCallback` (`fn() -> u64`) function pointers in `register_wasm_monotonic_clock_fn`.
        Some(unsafe { std::mem::transmute::<usize, MonotonicClockCallback>(addr) })
    }
}

/// Samples a strictly non-panicking monotonic nanosecond timestamp using the registered
/// [`MonotonicClockCallback`] when installed, or advancing the lock-free virtual counter by `1_000` ns.
#[must_use]
pub fn monotonic_clock_nanos_portable() -> u64 {
    registered_wasm_monotonic_clock_fn().map_or_else(
        || FALLBACK_VIRTUAL_NANOS.fetch_add(1_000, Ordering::Relaxed),
        |cb| cb(),
    )
}

/// Target-portable monotonic timestamp replacing direct [`std::time::Instant`] calls across
/// compiler, autotuner, coordination, and DCN subsystems.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct MonotonicInstant {
    /// Underlying platform representation.
    repr: MonotonicInstantRepr,
}

/// Internal representation of [`MonotonicInstant`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum MonotonicInstantRepr {
    /// Native / `WASI` OS monotonic clock sample.
    #[cfg(not(all(target_family = "wasm", target_os = "unknown")))]
    Std(std::time::Instant),
    /// Nanosecond counter sample from [`MonotonicClockCallback`] or virtual fallback clock.
    Nanos(u64),
}

impl MonotonicInstant {
    /// Captures the current monotonic timestamp without panicking on `wasm32-unknown-unknown`.
    #[must_use]
    pub fn now() -> Self {
        if let Some(cb) = registered_wasm_monotonic_clock_fn() {
            return Self {
                repr: MonotonicInstantRepr::Nanos(cb()),
            };
        }
        #[cfg(not(all(target_family = "wasm", target_os = "unknown")))]
        {
            Self {
                repr: MonotonicInstantRepr::Std(std::time::Instant::now()),
            }
        }
        #[cfg(all(target_family = "wasm", target_os = "unknown"))]
        {
            Self {
                repr: MonotonicInstantRepr::Nanos(monotonic_clock_nanos_portable()),
            }
        }
    }

    /// Constructs a synthetic [`MonotonicInstant`] from an explicit nanosecond tick value.
    ///
    /// # Arguments
    ///
    /// * `nanos` - Monotonic nanosecond tick counter.
    #[must_use]
    pub const fn from_nanos(nanos: u64) -> Self {
        Self {
            repr: MonotonicInstantRepr::Nanos(nanos),
        }
    }

    /// Returns the time elapsed since `self` was captured, saturating at [`Duration::ZERO`].
    #[must_use]
    pub fn elapsed(&self) -> Duration {
        Self::now().saturating_duration_since(*self)
    }

    /// Returns `self - earlier`, saturating to [`Duration::ZERO`] if `earlier` is later than `self`
    /// or if the clock source changed between samples.
    ///
    /// # Arguments
    ///
    /// * `earlier` - Earlier [`MonotonicInstant`] reference point.
    #[must_use]
    #[allow(clippy::missing_const_for_fn)]
    pub fn saturating_duration_since(self, earlier: Self) -> Duration {
        match (self.repr, earlier.repr) {
            #[cfg(not(all(target_family = "wasm", target_os = "unknown")))]
            (MonotonicInstantRepr::Std(now_i), MonotonicInstantRepr::Std(prev_i)) => {
                now_i.saturating_duration_since(prev_i)
            }
            (MonotonicInstantRepr::Nanos(now_ns), MonotonicInstantRepr::Nanos(prev_ns)) => {
                Duration::from_nanos(now_ns.saturating_sub(prev_ns))
            }
            #[cfg(not(all(target_family = "wasm", target_os = "unknown")))]
            (MonotonicInstantRepr::Std(_), MonotonicInstantRepr::Nanos(_))
            | (MonotonicInstantRepr::Nanos(_), MonotonicInstantRepr::Std(_)) => Duration::ZERO,
        }
    }

    /// Adds `duration` to `self`, saturating on overflow.
    ///
    /// # Arguments
    ///
    /// * `duration` - Offset [`Duration`] to add.
    #[must_use]
    #[allow(clippy::missing_const_for_fn)]
    pub fn saturating_add(self, duration: Duration) -> Self {
        let add_ns = u64::try_from(duration.as_nanos()).unwrap_or(u64::MAX);
        match self.repr {
            #[cfg(not(all(target_family = "wasm", target_os = "unknown")))]
            MonotonicInstantRepr::Std(inst) => {
                inst.checked_add(duration).map_or(self, |next| Self {
                    repr: MonotonicInstantRepr::Std(next),
                })
            }
            MonotonicInstantRepr::Nanos(ns) => Self {
                repr: MonotonicInstantRepr::Nanos(ns.saturating_add(add_ns)),
            },
        }
    }
}

impl Add<Duration> for MonotonicInstant {
    type Output = Self;

    fn add(self, rhs: Duration) -> Self::Output {
        self.saturating_add(rhs)
    }
}

#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use super::*;
    use std::sync::Mutex;

    /// Serializes global clock callback mutation across unit tests in this module.
    static CLOCK_TEST_LOCK: Mutex<()> = Mutex::new(());

    /// Deterministic test callback advancing by `5_000` ns per call.
    fn synthetic_clock_cb() -> u64 {
        static TICK: AtomicU64 = AtomicU64::new(10_000_000);
        TICK.fetch_add(5_000, Ordering::Relaxed)
    }

    #[test]
    fn monotonic_instant_std_and_callback_branches() {
        let _guard = CLOCK_TEST_LOCK.lock();
        register_wasm_monotonic_clock_fn(None);
        assert!(registered_wasm_monotonic_clock_fn().is_none());

        let v0 = monotonic_clock_nanos_portable();
        let v1 = monotonic_clock_nanos_portable();
        assert!(v1 > v0);

        let t_std_0 = MonotonicInstant::now();
        let t_std_1 = t_std_0 + Duration::from_millis(25);
        assert!(t_std_1 >= t_std_0);
        assert_eq!(
            t_std_1.saturating_duration_since(t_std_0),
            Duration::from_millis(25)
        );
        let _ = t_std_0.elapsed();
        // Saturating overflow branch on `Std::checked_add`
        let huge = Duration::from_secs(u64::MAX);
        let _ = t_std_0.saturating_add(huge);

        // Cross-representation saturating_duration_since returns ZERO
        let t_nanos_fixed = MonotonicInstant::from_nanos(42_000);
        assert_eq!(
            t_std_0.saturating_duration_since(t_nanos_fixed),
            Duration::ZERO
        );
        assert_eq!(
            t_nanos_fixed.saturating_duration_since(t_std_0),
            Duration::ZERO
        );

        // Registered callback mode
        register_wasm_monotonic_clock_fn(Some(synthetic_clock_cb));
        assert!(registered_wasm_monotonic_clock_fn().is_some());
        let c0 = MonotonicInstant::now();
        let c1 = MonotonicInstant::now();
        assert!(c1 > c0);
        assert!(c0.elapsed() >= Duration::from_nanos(5_000));
        let c2 = c1 + Duration::from_micros(10);
        assert_eq!(c2.saturating_duration_since(c1), Duration::from_micros(10));
        let p_cb = monotonic_clock_nanos_portable();
        assert!(p_cb >= 10_000_000);

        register_wasm_monotonic_clock_fn(None);
        assert!(registered_wasm_monotonic_clock_fn().is_none());
    }
}
