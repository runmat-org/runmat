//! Which run has to end when the memory of this machine no longer suffices for all of them.
//!
//! A run may use more memory than it requested as long as nobody else needs it: ending it then
//! helps no one. It ends when the machine no longer has what the other runs requested and do not
//! use yet. A run within its request is never ended for the memory of another.

const MIB: u64 = 1024 * 1024;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) struct RunMemory {
    pub requested: u64,
    pub used: u64,
}

impl RunMemory {
    fn excess(self) -> u64 {
        self.used.saturating_sub(self.requested)
    }

    fn unused(self) -> u64 {
        self.requested.saturating_sub(self.used)
    }

    /// The reason code of the run, which the command line turns into a sentence.
    pub(super) fn reason_code(self) -> String {
        format!(
            "memory-used-{}-of-{}-mib",
            self.used / MIB,
            self.requested / MIB
        )
    }
}

impl std::fmt::Display for RunMemory {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            formatter,
            "was ended because its machine ran short of memory. It used {:.2} GB and had requested {:.2} GB.",
            self.used as f64 / 1e9,
            self.requested as f64 / 1e9
        )
    }
}

/// The run furthest over its request, if the machine lacks memory that others are entitled to.
pub(super) fn run_to_end(runs: &[RunMemory], available: u64, reserve: u64) -> Option<usize> {
    let needed = runs
        .iter()
        .fold(reserve, |sum, run| sum.saturating_add(run.unused()));
    if available >= needed {
        return None;
    }
    (0..runs.len())
        .filter(|&run| runs[run].excess() > 0)
        .max_by_key(|&run| runs[run].excess())
}

/// What the system and the node agent keep for themselves.
pub(super) fn reserve(machine_bytes: u64) -> u64 {
    (machine_bytes / 50).clamp(128 * MIB, 1024 * MIB)
}

/// The memory this process and its children can still get: what the system has, or less where an
/// administrator limited the control group of the node agent.
pub(super) fn available(system_bytes: u64) -> u64 {
    #[cfg(target_os = "linux")]
    if let Some(group_bytes) = linux::control_group_available() {
        return system_bytes.min(group_bytes);
    }
    system_bytes
}

/// The memory of a process with each shared page divided among the processes that share it.
pub(super) fn proportional_bytes(process_id: u32) -> Option<u64> {
    #[cfg(target_os = "linux")]
    return linux::field_bytes(
        &std::fs::read_to_string(format!("/proc/{process_id}/smaps_rollup")).ok()?,
        "Pss:",
    );
    #[cfg(not(target_os = "linux"))]
    {
        let _ = process_id;
        None
    }
}

/// Tell Linux to end the processes of a run over its request first, should the memory run out
/// between two looks. Other systems have no such order.
pub(super) fn prefer_to_end(process_id: u32, preferred: bool) {
    #[cfg(target_os = "linux")]
    {
        let own = std::fs::read_to_string("/proc/self/oom_score_adj").unwrap_or_default();
        let score = if preferred { "1000" } else { own.trim() };
        // A process that has ended meanwhile needs no order.
        let _ = std::fs::write(format!("/proc/{process_id}/oom_score_adj"), score);
    }
    #[cfg(not(target_os = "linux"))]
    let _ = (process_id, preferred);
}

#[cfg(target_os = "linux")]
mod linux {
    use std::path::Path;

    pub(super) fn field_bytes(text: &str, name: &str) -> Option<u64> {
        let line = text.lines().find_map(|line| line.strip_prefix(name))?;
        let kibibytes: u64 = line.trim().strip_suffix("kB")?.trim().parse().ok()?;
        kibibytes.checked_mul(1024)
    }

    /// The least that any limited control group above this process has left.
    pub(super) fn control_group_available() -> Option<u64> {
        let groups = std::fs::read_to_string("/proc/self/cgroup").ok()?;
        let own = groups.lines().find_map(|line| line.strip_prefix("0::/"))?;
        let root = Path::new("/sys/fs/cgroup");
        root.join(own)
            .ancestors()
            .take_while(|group| group.starts_with(root))
            .filter_map(group_available)
            .min()
    }

    fn group_available(group: &Path) -> Option<u64> {
        let read = |name: &str| std::fs::read_to_string(group.join(name)).ok();
        // An unlimited group says "max".
        let limit: u64 = read("memory.max")?.trim().parse().ok()?;
        let current: u64 = read("memory.current")?.trim().parse().ok()?;
        // The system takes these file pages back before it ends a process.
        let reclaimable = read("memory.stat")?
            .lines()
            .find_map(|line| line.strip_prefix("inactive_file "))
            .and_then(|bytes| bytes.parse().ok())
            .unwrap_or(0);
        Some(limit.saturating_sub(current).saturating_add(reclaimable))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const GIB: u64 = 1024 * MIB;

    fn run(requested: u64, used: u64) -> RunMemory {
        RunMemory {
            requested: requested * GIB,
            used: used * GIB,
        }
    }

    /// The server reads the numbers from exactly this form.
    #[test]
    fn the_reason_names_used_and_requested_memory_in_whole_mebibytes() {
        let run = RunMemory {
            requested: GIB,
            used: 9346 * MIB + 7,
        };
        assert_eq!(run.reason_code(), "memory-used-9346-of-1024-mib");
    }

    #[test]
    fn a_run_alone_may_use_nearly_the_whole_machine() {
        let alone = [run(1, 120)];
        assert_eq!(run_to_end(&alone, 7 * GIB, GIB), None);
        assert_eq!(run_to_end(&alone, GIB / 2, GIB), Some(0));
    }

    #[test]
    fn a_run_within_its_request_is_never_ended() {
        // The second run has not used 60 GiB that it requested, and 40 are left.
        assert_eq!(
            run_to_end(&[run(8, 20), run(64, 4)], 40 * GIB, GIB),
            Some(0)
        );
        assert_eq!(run_to_end(&[run(8, 20), run(64, 4)], 61 * GIB, GIB), None);
        assert_eq!(run_to_end(&[run(8, 8), run(64, 64)], 0, GIB), None);
    }

    #[test]
    fn of_two_runs_over_their_request_the_one_further_over_ends() {
        let runs = [run(1, 5), run(30, 40), run(16, 16)];
        assert_eq!(run_to_end(&runs, 0, GIB), Some(1));
    }
}
