//! Physical observations are separate from injectable language time.
use std::{fmt, rc::Rc, time::Duration};

#[cfg(target_os = "linux")]
mod processor_frequency;
#[cfg(not(target_arch = "wasm32"))]
mod resolution;

/// Timer modes have distinct meanings; unsupported modes never alias another.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum RuntimeObservationClockMode {
    Performance,
    Processor,
    Real,
    Cpu,
}

struct Domain {
    #[cfg(not(target_arch = "wasm32"))]
    origin: runmat_time::Instant,
    nominal_resolution: Option<Duration>,
}

/// Opaque, process-local identity retained by both the clock and its samples.
/// No numeric ID or serialized value can construct or select a clock domain.
#[derive(Clone)]
pub struct RuntimeObservationClockDomain(Rc<Domain>);

impl RuntimeObservationClockDomain {
    /// Kernel-reported resolution of this exact monotonic timer. This is
    /// neither measurement overhead nor a processor-frequency estimate.
    pub fn nominal_resolution(&self) -> Option<Duration> {
        self.0.nominal_resolution
    }
}

impl PartialEq for RuntimeObservationClockDomain {
    fn eq(&self, other: &Self) -> bool {
        Rc::ptr_eq(&self.0, &other.0)
    }
}
impl Eq for RuntimeObservationClockDomain {}
impl fmt::Debug for RuntimeObservationClockDomain {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("RuntimeObservationClockDomain(..)")
    }
}

/// A genuine platform-issued performance clock. There is no public constructor
/// or custom sampling closure. Cloning retains this exact physical domain.
#[derive(Clone, Debug)]
pub struct RuntimePhysicalObservationClock {
    domain: RuntimeObservationClockDomain,
}

#[derive(Clone, Debug)]
pub struct RuntimePhysicalClockObservation {
    domain: RuntimeObservationClockDomain,
    monotonic: Duration,
    epoch: Duration,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum RuntimeObservationComparisonError {
    DifferentDomain,
    NonMonotonic,
}

impl RuntimePhysicalObservationClock {
    pub fn domain(&self) -> &RuntimeObservationClockDomain {
        &self.domain
    }

    /// Optional host CPU frequency estimate, separate from the timer itself.
    pub(in crate::context) fn estimated_processor_frequency_hz(
        &self,
    ) -> Option<std::num::NonZeroU64> {
        #[cfg(target_os = "linux")]
        {
            processor_frequency::platform()
        }
        #[cfg(not(target_os = "linux"))]
        {
            None
        }
    }

    /// Samples monotonic time, then the adjustable Unix epoch clock. They are
    /// sequential observations, not an atomic correlation or a precision claim.
    /// Clock failure is unavailable, never a synthetic zero timestamp.
    pub fn observe(&self) -> Option<RuntimePhysicalClockObservation> {
        #[cfg(not(target_arch = "wasm32"))]
        {
            let monotonic =
                runmat_time::Instant::now().checked_duration_since(self.domain.0.origin)?;
            let epoch = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .ok()?;
            Some(RuntimePhysicalClockObservation {
                domain: self.domain.clone(),
                monotonic,
                epoch,
            })
        }
        #[cfg(target_arch = "wasm32")]
        {
            None
        }
    }
}

impl RuntimePhysicalClockObservation {
    pub fn domain(&self) -> &RuntimeObservationClockDomain {
        &self.domain
    }

    pub fn epoch_since_unix(&self) -> Duration {
        self.epoch
    }

    /// Epoch adjustments do not affect performance elapsed-time comparisons.
    pub fn checked_elapsed_since(
        &self,
        earlier: &Self,
    ) -> Result<Duration, RuntimeObservationComparisonError> {
        if self.domain != earlier.domain {
            return Err(RuntimeObservationComparisonError::DifferentDomain);
        }
        self.monotonic
            .checked_sub(earlier.monotonic)
            .ok_or(RuntimeObservationComparisonError::NonMonotonic)
    }
}

pub(super) fn platform(origin: runmat_time::Instant) -> Option<RuntimePhysicalObservationClock> {
    #[cfg(not(target_arch = "wasm32"))]
    {
        Some(RuntimePhysicalObservationClock {
            domain: RuntimeObservationClockDomain(Rc::new(Domain {
                origin,
                nominal_resolution: resolution::platform(),
            })),
        })
    }
    #[cfg(target_arch = "wasm32")]
    {
        let _ = origin;
        None
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use super::*;

    #[test]
    fn physical_samples_keep_domains_and_do_not_subtract_epoch_adjustments() {
        let clock = platform(runmat_time::Instant::now()).unwrap();
        #[cfg(any(target_os = "linux", target_os = "macos", windows))]
        assert!(clock
            .domain()
            .nominal_resolution()
            .is_some_and(|step| !step.is_zero()));
        let first = clock.observe().unwrap();
        let second = clock.clone().observe().unwrap();
        assert_eq!(first.domain(), second.domain());
        assert_eq!(
            first.domain().nominal_resolution(),
            clock.domain().nominal_resolution()
        );
        assert!(second.checked_elapsed_since(&first).is_ok());
        let other = platform(runmat_time::Instant::now())
            .unwrap()
            .observe()
            .unwrap();
        assert_eq!(
            other.checked_elapsed_since(&first),
            Err(RuntimeObservationComparisonError::DifferentDomain)
        );
        let mut later = first.clone();
        later.monotonic += Duration::from_secs(2);
        later.epoch = Duration::ZERO;
        assert_eq!(
            later.checked_elapsed_since(&first),
            Ok(Duration::from_secs(2))
        );
        assert_eq!(
            first.checked_elapsed_since(&later),
            Err(RuntimeObservationComparisonError::NonMonotonic)
        );
    }
}
