//! The physical memory of the machine or container this process runs on, and what this process
//! holds of it. Hosts and the runtime read the same measurement, so every memory limit a local run
//! applies derives from one probe.
use std::io;

#[cfg(target_os = "macos")]
mod macos;

/// The share of available memory a run is admitted, as numerator over denominator: three
/// quarters. The remaining quarter is left for the operating system, the Desktop window and
/// other programs, which keep allocating while a run meshes and solves.
pub const ADMITTED_SHARE: (u64, u64) = (3, 4);

/// One reading of this machine's memory and the budget a local run is admitted from it.
///
/// Every local memory limit (meshing ceilings, the solve's resident ceiling, publication
/// staging) derives from `admitted_bytes`. The reading is a snapshot taken when the run starts;
/// runtime ceilings and cancellation remain authoritative.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MachineMemory {
    /// Physical memory installed (or the container's limit); absent where it is not read.
    pub installed_bytes: Option<u64>,
    /// Physical memory available to new work when the reading was taken.
    pub available_bytes: u64,
    /// `available_bytes` times [`ADMITTED_SHARE`].
    pub admitted_bytes: u64,
}

impl MachineMemory {
    /// The budget of a machine with `available_bytes` free now. Hosts and tests inject the
    /// reading here; [`MachineMemory::read`] takes it from the operating system.
    pub fn from_reading(installed_bytes: Option<u64>, available_bytes: u64) -> io::Result<Self> {
        let (numerator, denominator) = ADMITTED_SHARE;
        let admitted_bytes =
            (u128::from(available_bytes) * u128::from(numerator) / u128::from(denominator)) as u64;
        if admitted_bytes == 0 {
            return Err(io::Error::other(
                "local memory discovery returned no available capacity",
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

    /// How the budget was derived, for diagnostics: "3/4 of the 1.14 GB available (7.60 GB
    /// installed)".
    pub fn basis(&self) -> String {
        let (numerator, denominator) = ADMITTED_SHARE;
        let installed = self
            .installed_bytes
            .map(|bytes| format!(" ({} installed)", gigabytes(bytes)))
            .unwrap_or_default();
        format!(
            "{numerator}/{denominator} of the {} of memory available when the run started{installed}",
            gigabytes(self.available_bytes)
        )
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
#[cfg(target_os = "macos")]
pub fn installed_memory_bytes() -> Option<u64> {
    None
}

#[cfg(not(target_os = "macos"))]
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
    fn the_admitted_budget_is_three_quarters_of_the_injected_available_memory() {
        // The reading of the 7.6 GB laptop whose bracket solve failed at an 853 MB ceiling.
        let laptop = MachineMemory::from_reading(Some(7_600_000_000), 1_138_061_312).unwrap();
        assert_eq!(laptop.admitted_bytes, 853_545_984);
        assert_eq!(
            laptop.basis(),
            "3/4 of the 1.14 GB of memory available when the run started (7.60 GB installed)"
        );
        // The same machine with its memory free admits proportionally more: no fixed ceiling.
        let idle = MachineMemory::from_reading(Some(7_600_000_000), 6_000_000_000).unwrap();
        assert_eq!(idle.admitted_bytes, 4_500_000_000);
        assert!(idle.basis().ends_with("(7.60 GB installed)"));
        assert!(MachineMemory::from_reading(None, 1).is_err());
        assert!(!MachineMemory::from_reading(None, 4)
            .unwrap()
            .basis()
            .contains("installed"));
    }

    #[test]
    fn this_machine_admits_memory_and_this_process_holds_some() {
        let admissible = admissible_memory_bytes().unwrap();
        assert!(admissible > 0 && admissible <= available_memory_bytes().unwrap());
        assert!(process_footprint_bytes().unwrap() > 0);
    }
}
