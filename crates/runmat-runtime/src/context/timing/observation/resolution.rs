//! Resolution of the same platform primitive used by the selected Instant.
use std::time::Duration;

// Rust 1.90 std uses CLOCK_MONOTONIC on Linux, CLOCK_UPTIME_RAW on Darwin,
// and QueryPerformanceCounter on Windows. Keep these mappings in sync with
// the std backend if the toolchain changes its source clock.
#[cfg(any(target_os = "linux", target_os = "macos"))]
pub(super) fn platform(mode: super::RuntimeObservationClockMode) -> Option<Duration> {
    use super::RuntimeObservationClockMode as Mode;
    #[cfg(target_os = "linux")]
    let monotonic = libc::CLOCK_MONOTONIC;
    #[cfg(target_os = "macos")]
    let monotonic = libc::CLOCK_UPTIME_RAW;
    let selected = match mode {
        Mode::Performance | Mode::Processor => monotonic,
        Mode::Real => libc::CLOCK_REALTIME,
        // getrusage reports microseconds.
        Mode::Cpu => return Some(Duration::from_micros(1)),
    };
    let mut resolution = std::mem::MaybeUninit::<libc::timespec>::uninit();
    // SAFETY: clock_getres writes one timespec into a live, aligned slot on
    // success. The slot is read only after the OS returns success.
    if unsafe { libc::clock_getres(selected, resolution.as_mut_ptr()) } != 0 {
        return None;
    }
    // SAFETY: successful clock_getres initialized the slot.
    let resolution = unsafe { resolution.assume_init() };
    let seconds = u64::try_from(resolution.tv_sec).ok()?;
    let nanos = u32::try_from(resolution.tv_nsec).ok()?;
    if nanos >= 1_000_000_000 || (seconds == 0 && nanos == 0) {
        return None;
    }
    Some(Duration::new(seconds, nanos))
}

#[cfg(windows)]
pub(super) fn platform(mode: super::RuntimeObservationClockMode) -> Option<Duration> {
    use super::RuntimeObservationClockMode as Mode;
    match mode {
        // GetProcessTimes and the system time use 100 ns units.
        Mode::Cpu | Mode::Real => return Some(Duration::from_nanos(100)),
        Mode::Performance | Mode::Processor => {}
    }
    use windows_sys::Win32::System::Performance::QueryPerformanceFrequency;

    let mut frequency = 0_i64;
    // SAFETY: the output pointer refers to a writable i64 for the entire call.
    if unsafe { QueryPerformanceFrequency(&mut frequency) } == 0 || frequency <= 0 {
        return None;
    }
    let frequency = u64::try_from(frequency).ok()?;
    // The selected sample carrier represents whole nanoseconds. Round a
    // fractional tick up rather than claim sub-carrier precision.
    Some(Duration::from_nanos(1_000_000_000_u64.div_ceil(frequency)))
}

#[cfg(not(any(target_os = "linux", target_os = "macos", windows)))]
pub(super) fn platform(_mode: super::RuntimeObservationClockMode) -> Option<Duration> {
    None
}
