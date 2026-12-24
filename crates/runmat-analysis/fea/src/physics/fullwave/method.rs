//! Which linear solver runs, and why.
//!
//! The time of the direct solver does not depend on the frequency, but it needs more memory
//! than the iterative one. `LinearMethod::Auto` runs it wherever its factors fit the memory
//! the run is admitted. What they need is read off the
//! elimination order, before any number is computed.
use std::fmt;

/// Share of the free memory the direct solver may be estimated to need. The estimate bounds
/// the entries of the factors and fronts; the rest covers the allocator and the solution.
const USABLE_SHARE: f64 = 0.9;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum LinearSolver {
    #[default]
    Direct,
    Iterative,
}

/// Why a linear solver ran.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub enum MethodReason {
    /// The caller asked for it.
    #[default]
    Requested,
    /// First-order elements have the direct solver only.
    FirstOrder,
    DirectFits {
        needed_bytes: u64,
        free_bytes: u64,
    },
    DirectTooLarge {
        needed_bytes: u64,
        free_bytes: u64,
    },
    /// Nothing tells how much memory there is, so the solver that needs less runs.
    MemoryUnknown,
    /// The direct solver ran first and missed the accepted residual.
    DirectInaccurate {
        relative_residual: f64,
    },
    /// The direct solver ran first and needed more memory than there was: because single
    /// precision failed and double precision did not fit, or because an allocation failed.
    DirectOutOfMemory {
        needed_bytes: u64,
    },
    /// The direct solver ran first and its factorization failed.
    DirectFailed,
}

/// The linear solver of one frequency.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct MethodChoice {
    pub solver: LinearSolver,
    pub reason: MethodReason,
}

impl MethodChoice {
    pub(super) fn requested(solver: LinearSolver) -> Self {
        Self {
            solver,
            reason: MethodReason::Requested,
        }
    }

    pub(super) fn iterative(reason: MethodReason) -> Self {
        Self {
            solver: LinearSolver::Iterative,
            reason,
        }
    }

    /// The choice between both solvers from the bytes the direct one needs and those free.
    pub(super) fn by_memory(needed_bytes: u64, free_bytes: Option<u64>) -> Self {
        let Some(free_bytes) = free_bytes else {
            return Self::iterative(MethodReason::MemoryUnknown);
        };
        if needed_bytes > usable(free_bytes) {
            return Self::iterative(MethodReason::DirectTooLarge {
                needed_bytes,
                free_bytes,
            });
        }
        Self {
            solver: LinearSolver::Direct,
            reason: MethodReason::DirectFits {
                needed_bytes,
                free_bytes,
            },
        }
    }

    /// A message for the user when the direct solver was tried and given up.
    pub fn notice(&self) -> Option<String> {
        use MethodReason::*;
        matches!(
            self.reason,
            DirectInaccurate { .. } | DirectOutOfMemory { .. } | DirectFailed
        )
        .then(|| self.to_string())
    }

    /// Flat encoding for rank transport.
    pub(super) fn pack(&self) -> [f64; 4] {
        use MethodReason::*;
        let (code, a, b) = match self.reason {
            Requested => (0, 0.0, 0.0),
            FirstOrder => (1, 0.0, 0.0),
            DirectFits {
                needed_bytes,
                free_bytes,
            } => (2, needed_bytes as f64, free_bytes as f64),
            DirectTooLarge {
                needed_bytes,
                free_bytes,
            } => (3, needed_bytes as f64, free_bytes as f64),
            MemoryUnknown => (4, 0.0, 0.0),
            DirectInaccurate { relative_residual } => (5, relative_residual, 0.0),
            DirectOutOfMemory { needed_bytes } => (6, needed_bytes as f64, 0.0),
            DirectFailed => (7, 0.0, 0.0),
        };
        let iterative = self.solver == LinearSolver::Iterative;
        [f64::from(u8::from(iterative)), f64::from(code), a, b]
    }

    pub(super) fn unpack(values: &[f64]) -> Option<Self> {
        use MethodReason::*;
        let &[iterative, code, a, b] = values else {
            return None;
        };
        let (needed_bytes, free_bytes) = (a as u64, b as u64);
        let reason = match code as u8 {
            0 => Requested,
            1 => FirstOrder,
            2 => DirectFits {
                needed_bytes,
                free_bytes,
            },
            3 => DirectTooLarge {
                needed_bytes,
                free_bytes,
            },
            4 => MemoryUnknown,
            5 => DirectInaccurate {
                relative_residual: a,
            },
            6 => DirectOutOfMemory { needed_bytes },
            7 => DirectFailed,
            _ => return None,
        };
        let solver = if iterative == 0.0 {
            LinearSolver::Direct
        } else {
            LinearSolver::Iterative
        };
        Some(Self { solver, reason })
    }
}

/// Bytes the direct solver may be estimated to need when `free_bytes` are free.
pub(super) fn usable(free_bytes: u64) -> u64 {
    (free_bytes as f64 * USABLE_SHARE) as u64
}

fn gigabytes(bytes: u64) -> String {
    format!("{:.2} GB", bytes as f64 / 1e9)
}

impl fmt::Display for MethodChoice {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        use MethodReason::*;
        f.write_str(match self.solver {
            LinearSolver::Direct => "Direct solver: ",
            LinearSolver::Iterative => "Iterative solver: ",
        })?;
        match self.reason {
            Requested => f.write_str("requested for this run."),
            FirstOrder => f.write_str("first-order elements always use it."),
            DirectFits {
                needed_bytes,
                free_bytes,
            } => write!(
                f,
                "it needs about {} and {} of the memory for this run is free.",
                gigabytes(needed_bytes),
                gigabytes(free_bytes)
            ),
            DirectTooLarge {
                needed_bytes,
                free_bytes,
            } => write!(
                f,
                "the direct solver needs about {}, too much for the {} of memory free for this run.",
                gigabytes(needed_bytes),
                gigabytes(free_bytes)
            ),
            MemoryUnknown => f.write_str(
                "it needs less memory than the direct solver, and the memory of this machine could not be read.",
            ),
            DirectInaccurate { relative_residual } => write!(
                f,
                "the direct solver ran first and stopped at a relative residual of {relative_residual:.1e}, above the accepted {:.0e}.",
                super::linear::RESIDUAL_TARGET
            ),
            DirectOutOfMemory { needed_bytes: 0 } => {
                f.write_str("the direct solver ran first and ran out of memory.")
            }
            DirectOutOfMemory { needed_bytes } => write!(
                f,
                "the direct solver ran first and ran out of memory; it needed about {}.",
                gigabytes(needed_bytes)
            ),
            DirectFailed => f.write_str("the direct solver ran first and its factorization failed."),
        }
    }
}

/// Memory one frequency may use.
#[derive(Debug, Clone, Copy)]
pub(super) enum PointMemory {
    /// What the process budget leaves when the solver is chosen; `None` for the default share
    /// of the machine.
    Process(Option<u64>),
    /// A lane's share of a sweep: the bytes for its matrix values, factors and vectors.
    Lane(u64),
}

impl PointMemory {
    /// Bytes free for the solver of a matrix whose values take `value_bytes`.
    pub fn free_bytes(self, value_bytes: u64) -> Option<u64> {
        match self {
            Self::Process(budget) => free_process_bytes(budget),
            Self::Lane(share) => Some(share.saturating_sub(value_bytes)),
        }
    }
}

/// The budget less what the process holds now; `None` when the machine's memory cannot be
/// read and no budget was given.
#[cfg(not(target_arch = "wasm32"))]
pub(super) fn free_process_bytes(budget: Option<u64>) -> Option<u64> {
    use runmat_cpu_execution::machine_memory::{admissible_memory_bytes, process_footprint_bytes};
    let budget = budget.or_else(|| admissible_memory_bytes().ok())?;
    Some(budget.saturating_sub(process_footprint_bytes().unwrap_or(0)))
}

/// In the browser the 32-bit address space bounds the process. Three quarters of it are
/// admitted, the share a native run gets of the machine's memory.
#[cfg(target_arch = "wasm32")]
pub(super) fn free_process_bytes(budget: Option<u64>) -> Option<u64> {
    const PAGE: u64 = 65_536;
    let budget = budget.unwrap_or((1 << 32) / 4 * 3);
    let held = core::arch::wasm32::memory_size::<0>() as u64 * PAGE;
    Some(budget.saturating_sub(held))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_direct_solver_runs_only_within_the_margin() {
        let choose = |needed, free| MethodChoice::by_memory(needed, free);
        assert_eq!(choose(90, Some(100)).solver, LinearSolver::Direct);
        assert_eq!(choose(91, Some(100)).solver, LinearSolver::Iterative);
        assert_eq!(choose(0, None).solver, LinearSolver::Iterative);
        assert_eq!(choose(0, None).reason, MethodReason::MemoryUnknown);
    }

    #[test]
    fn every_reason_survives_transport_and_only_a_fallback_gives_a_notice() {
        use MethodReason::*;
        let (needed_bytes, free_bytes) = (74_500_000_000, 32_000_000_000);
        let cases = [
            (Requested, false),
            (FirstOrder, false),
            (
                DirectFits {
                    needed_bytes,
                    free_bytes,
                },
                false,
            ),
            (
                DirectTooLarge {
                    needed_bytes,
                    free_bytes,
                },
                false,
            ),
            (MemoryUnknown, false),
            (
                DirectInaccurate {
                    relative_residual: 3e-7,
                },
                true,
            ),
            (DirectOutOfMemory { needed_bytes }, true),
            (DirectFailed, true),
        ];
        for (reason, notice) in cases {
            for solver in [LinearSolver::Direct, LinearSolver::Iterative] {
                let choice = MethodChoice { solver, reason };
                assert_eq!(MethodChoice::unpack(&choice.pack()), Some(choice));
                assert_eq!(choice.notice().is_some(), notice);
            }
        }
        assert_eq!(MethodChoice::unpack(&[0.0, 8.0, 0.0, 0.0]), None);
        assert_eq!(
            MethodChoice::by_memory(needed_bytes, Some(free_bytes)).to_string(),
            "Iterative solver: the direct solver needs about 74.50 GB, too much for the 32.00 GB of memory free for this run."
        );
    }
}
