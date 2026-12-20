//! Read one Linux CPUFreq policy estimate without enumerating CPUs.

use std::{io::Read, num::NonZeroU64};

pub(super) fn platform() -> Option<NonZeroU64> {
    // The kernel's cpu0 symlink identifies its exact CPUFreq policy. This
    // attribute gives the current estimate in kHz; it may be the driver's
    // last requested frequency. It is neither a timer rate nor a benchmark.
    let input =
        std::fs::File::open("/sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq").ok()?;
    read_hertz(input)
}

fn read_hertz(mut input: impl Read) -> Option<NonZeroU64> {
    // A u64 fits in 20 decimal digits. Require a complete, single kernel
    // record and refuse a full buffer rather than interpreting a prefix.
    let mut buffer = [0; 24];
    let mut size = 0;
    loop {
        if size == buffer.len() {
            return None;
        }
        let read = input.read(&mut buffer[size..]).ok()?;
        if read == 0 {
            break;
        }
        size += read;
    }
    let digits = buffer[..size].strip_suffix(b"\n")?;
    if digits.is_empty() || digits.len() > 20 || !digits.iter().all(u8::is_ascii_digit) {
        return None;
    }
    let kilohertz = std::str::from_utf8(digits).ok()?.parse::<u64>().ok()?;
    NonZeroU64::new(kilohertz.checked_mul(1_000)?)
}

#[cfg(test)]
mod tests;
