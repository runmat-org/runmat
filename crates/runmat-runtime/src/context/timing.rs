//! One session's timing state and its separately injectable platform clock.

mod platform;
mod benchmark;
mod deterministic;
mod calendar_instant;
mod observation;
pub use benchmark::{
    measure_selected_benchmark, measure_selected_numerical_benchmark,
    measure_selected_workload_column, BenchmarkTask, NumericalBenchmarkTask,
};
pub use calendar_instant::RuntimeCalendarInstant;
pub use deterministic::DeterministicTimingService;
pub use observation::{
    RuntimeObservationClockDomain, RuntimeObservationClockMode, RuntimeObservationComparisonError,
    RuntimePhysicalClockObservation, RuntimePhysicalObservationClock,
};
pub(crate) use platform::ZonedCivilCalendar;

use super::RuntimeServiceFuture;
use runmat_execution::profiling::CommandThreadCpuSampler;
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Duration;

pub(super) fn platform_service() -> std::rc::Rc<dyn RuntimeTimingService> {
    std::rc::Rc::new(platform::PlatformTimingService::new())
}

static NEXT_STOPWATCH_TOKEN: AtomicU64 = AtomicU64::new(1);

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub(crate) struct StopwatchToken(u64);

impl StopwatchToken {
    pub(crate) fn from_raw(raw: u64) -> Self {
        Self(raw)
    }

    pub(crate) fn raw(self) -> u64 {
        self.0
    }
}

pub trait RuntimeTimingService {
    /// Optional genuine physical observation capability. Logical services keep
    /// this unavailable. Invocation consumers must select it through the timing
    /// port, which also checks the admitted invocation's declared clock policy.
    fn physical_observation_clock(
        &self,
        _mode: RuntimeObservationClockMode,
    ) -> Option<RuntimePhysicalObservationClock> {
        None
    }

    /// Monotonic elapsed time in this service's clock domain.
    fn monotonic_elapsed(&self) -> Duration;

    /// Wall-clock time since the Unix epoch for externally visible event stamps.
    /// Scheduling must use `monotonic_elapsed`, never this adjustable clock.
    /// Logical services may advance on reads; physical telemetry/profiling
    /// must use their independent host observation clocks instead.
    fn wall_time_since_epoch(&self) -> Duration;

    /// Resolve a timezone-naive local calendar time against this session's
    /// host timezone policy. Ambiguous and nonexistent local times are
    /// unavailable rather than silently mapped through ambient global state.
    fn local_datetime_to_instant(
        &self,
        local: chrono::NaiveDateTime,
    ) -> Option<RuntimeCalendarInstant>;

    /// Interpret a signed absolute instant without consulting an ambient clock.
    fn local_datetime_at_instant(
        &self,
        instant: RuntimeCalendarInstant,
    ) -> Option<chrono::NaiveDateTime>;

    /// Process CPU seconds; unsupported hosts report unavailable, not wall time.
    fn process_cpu_seconds(&self) -> Option<f64>;

    /// Logical CPU counters never create physical profiling evidence.
    fn command_thread_cpu_sampler(&self) -> Option<Arc<dyn CommandThreadCpuSampler>> {
        None
    }

    /// A cold, nonblocking wait; dropping its future abandons this wait.
    fn sleep(&self, duration: Duration) -> RuntimeServiceFuture<Result<(), crate::RuntimeError>>;
}

#[derive(Debug)]
pub(crate) struct TimingSessionState {
    pause_enabled: bool,
    latest: Option<Duration>,
    starts: HashMap<StopwatchToken, Duration>,
}

impl Default for TimingSessionState {
    fn default() -> Self {
        Self {
            pause_enabled: true,
            latest: None,
            starts: HashMap::new(),
        }
    }
}

impl TimingSessionState {
    pub(crate) fn pause_enabled(&self) -> bool {
        self.pause_enabled
    }

    pub(crate) fn set_pause_enabled(&mut self, enabled: bool) -> bool {
        std::mem::replace(&mut self.pause_enabled, enabled)
    }

    /// A no-output start updates only the latest clock instant, keeping
    /// repeated `tic; toc;` at constant retained state. Published tokens are
    /// unique within this process generation and valid only in this session.
    pub(crate) fn start(&mut self, now: Duration, publish: bool) -> Option<StopwatchToken> {
        if !publish {
            self.latest = Some(now);
            return None;
        }
        let raw = NEXT_STOPWATCH_TOKEN
            .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |id| id.checked_add(1))
            .ok()?;
        let token = StopwatchToken(raw);
        self.starts.insert(token, now);
        self.latest = Some(now);
        Some(token)
    }

    pub(crate) fn start_for(&self, token: StopwatchToken) -> Option<Duration> {
        self.starts.get(&token).copied()
    }

    pub(crate) fn latest_start(&self) -> Option<Duration> {
        self.latest
    }
}

#[cfg(test)]
mod tests;
