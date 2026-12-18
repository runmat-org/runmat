//! The physical memory of the machine or container this process runs on, and what this process
//! holds of it. Hosts and the runtime read the same measurement, so every memory limit a local run
//! applies derives from one probe.
use std::io;

#[cfg(target_os = "macos")]
mod macos;

/// The share of installed physical memory a run is admitted, as numerator over denominator:
/// three quarters (nallana, 2026-12-17). The remaining quarter is left for the operating system.
/// The memory this app itself holds is taken from the admitted share where a run's worker budget
/// is derived (`worker_memory_bytes` in the native runner), from a reading of the process.
pub const ADMITTED_SHARE: (u64, u64) = (3, 4);

/// One reading of this machine's memory and the budget a local run is admitted from it.
///
/// Every local memory limit (meshing ceilings, the solve's resident ceiling, publication
/// staging) derives from `admitted_bytes`: [`ADMITTED_SHARE`] of the installed physical memory,
/// bounded by the container's limit. Memory other programs hold does not lower the budget; a
/// study that fits the budget but not the memory free now runs with a heads-up that it may slow
/// down. Where the installed memory cannot be read, the share is taken of the memory available
/// now.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MachineMemory {
    /// Physical memory installed (or the container's limit); absent where it is not read.
    pub installed_bytes: Option<u64>,
    /// Physical memory available to new work when the reading was taken.
    pub available_bytes: u64,
    /// [`ADMITTED_SHARE`] of `installed_bytes`, or of `available_bytes` without it.
    pub admitted_bytes: u64,
}

impl MachineMemory {
    /// The budget of a machine with `installed_bytes` of physical memory and `available_bytes`
    /// free now. Hosts and tests inject the reading here; [`MachineMemory::read`] takes it from
    /// the operating system.
    pub fn from_reading(installed_bytes: Option<u64>, available_bytes: u64) -> io::Result<Self> {
        let (numerator, denominator) = ADMITTED_SHARE;
        let basis = installed_bytes.unwrap_or(available_bytes);
        let admitted_bytes =
            (u128::from(basis) * u128::from(numerator) / u128::from(denominator)) as u64;
        if admitted_bytes == 0 {
            return Err(io::Error::other(
                "local memory discovery returned no memory capacity",
            ));
        }
        Ok(Self {
            installed_bytes,
            available_bytes,
            admitted_bytes,
        })
    }

    /// This machine's memory now.
    pub fn read() -> io::Result<Self> {
        Self::from_reading(installed_memory_bytes(), available_memory_bytes()?)
    }

    /// How the budget was derived, for diagnostics: "3/4 of the 7.60 GB of physical memory
    /// installed".
    pub fn basis(&self) -> String {
        let (numerator, denominator) = ADMITTED_SHARE;
        match self.installed_bytes {
            Some(installed) => format!(
                "{numerator}/{denominator} of the {} of physical memory installed",
                gigabytes(installed)
            ),
            None => format!(
                "{numerator}/{denominator} of the {} of memory available when the run started (the installed memory could not be read)",
                gigabytes(self.available_bytes)
            ),
        }
    }
}

/// Bytes as decimal gigabytes with two decimals, the unit operating systems report RAM in.
pub fn gigabytes(bytes: u64) -> String {
    format!("{:.2} GB", bytes as f64 / 1.0e9)
}

/// The memory this machine admits for work now ([`MachineMemory::read`]). A machine whose
/// available memory cannot be read gets an error; no portable constant stands in for it.
pub fn admissible_memory_bytes() -> io::Result<u64> {
    MachineMemory::read().map(|memory| memory.admitted_bytes)
}

/// This process's physical footprint.
pub fn process_footprint_bytes() -> io::Result<u64> {
    process_footprint_and_peak_bytes().map(|(bytes, _)| bytes)
}

/// This process's physical footprint now and its lifetime maximum. On macOS this is resident
/// and compressed dirty memory, the figure the kernel charges the process for memory pressure;
/// elsewhere it is resident memory, reported for both.
#[cfg(target_os = "macos")]
pub fn process_footprint_and_peak_bytes() -> io::Result<(u64, u64)> {
    macos::process_footprint()
}

#[cfg(not(target_os = "macos"))]
pub fn process_footprint_and_peak_bytes() -> io::Result<(u64, u64)> {
    let pid = sysinfo::get_current_pid().map_err(io::Error::other)?;
    let mut system = sysinfo::System::new();
    system.refresh_process_specifics(pid, sysinfo::ProcessRefreshKind::new().with_memory());
    system
        .process(pid)
        .map(|process| (process.memory(), process.memory()))
        .ok_or_else(|| io::Error::other("this process's resident memory is not readable"))
}

/// Physical memory available to new work on this machine, bounded by the container's free
/// memory when the process runs in one.
#[cfg(target_os = "macos")]
pub fn available_memory_bytes() -> io::Result<u64> {
    macos::available_memory()
}

#[cfg(not(target_os = "macos"))]
pub fn available_memory_bytes() -> io::Result<u64> {
    let mut system = sysinfo::System::new();
    system.refresh_memory();
    Ok(usable_memory(
        system.available_memory(),
        system.cgroup_limits().map(|limit| limit.free_memory),
    ))
}

/// Physical memory installed, bounded by the container's limit when the process runs in one.
pub fn installed_memory_bytes() -> Option<u64> {
    let mut system = sysinfo::System::new();
    system.refresh_memory();
    let installed = system.total_memory();
    let installed = system
        .cgroup_limits()
        .map_or(installed, |limit| installed.min(limit.total_memory));
    (installed > 0).then_some(installed)
}

#[cfg(any(not(target_os = "macos"), test))]
fn usable_memory(host_available: u64, container_available: Option<u64>) -> u64 {
    container_available.map_or(host_available, |available| host_available.min(available))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn container_memory_cannot_advertise_host_capacity() {
        assert_eq!(usable_memory(16_000, Some(2_000)), 2_000);
        assert_eq!(usable_memory(2_000, Some(16_000)), 2_000);
        assert_eq!(usable_memory(16_000, None), 16_000);
        assert_eq!(usable_memory(16_000, Some(0)), 0);
    }

    #[test]
    fn the_admitted_budget_is_three_quarters_of_the_injected_installed_memory() {
        // The 7.6 GB laptop whose bracket solve failed at an 853 MB ceiling (3/4 of the 1.14 GB
        // it had free): the budget no longer depends on what other programs hold.
        let busy = MachineMemory::from_reading(Some(7_600_000_000), 1_138_061_312).unwrap();
        assert_eq!(busy.admitted_bytes, 5_700_000_000);
        assert_eq!(
            busy.basis(),
            "3/4 of the 7.60 GB of physical memory installed"
        );
        let idle = MachineMemory::from_reading(Some(7_600_000_000), 6_000_000_000).unwrap();
        assert_eq!(idle.admitted_bytes, busy.admitted_bytes);
        assert_eq!(idle.available_bytes, 6_000_000_000);
        // Without an installed reading the share is of the memory available now, and says so.
        let unread = MachineMemory::from_reading(None, 1_138_061_312).unwrap();
        assert_eq!(unread.admitted_bytes, 853_545_984);
        assert!(unread.basis().contains("could not be read"));
        assert!(MachineMemory::from_reading(None, 1).is_err());
    }

    #[test]
    fn this_machine_admits_memory_and_this_process_holds_some() {
        let admissible = admissible_memory_bytes().unwrap();
        let installed = installed_memory_bytes().expect("installed memory is readable here");
        assert!(admissible > 0 && admissible < installed);
        assert!(process_footprint_bytes().unwrap() > 0);
    }
}
