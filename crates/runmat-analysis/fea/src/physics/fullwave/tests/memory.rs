//! The memory estimate that chooses the linear solver against the memory a solve takes.
use super::super::*;
use super::patch::PatchMesh;

/// Solves one frequency and returns the estimate its solver was chosen by and the most this
/// process grew from the choice on, sampled while it ran.
fn estimate_and_growth(
    label: &str,
    problem: &FullWaveProblem,
    frequency_hz: f64,
    method: LinearMethod,
) -> (u64, u64) {
    use runmat_cpu_execution::machine_memory::{admissible_memory_bytes, process_footprint_bytes};
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
    let budget = admissible_memory_bytes().unwrap();
    let options = SweepOptions {
        method,
        memory_bytes: Some(budget),
    };
    let mut solver = FrequencySolver::new(problem, options).unwrap();
    let (running, peak) = (AtomicBool::new(true), AtomicU64::new(0));
    let solution = std::thread::scope(|scope| {
        scope.spawn(|| {
            while running.load(Relaxed) {
                peak.fetch_max(process_footprint_bytes().unwrap(), Relaxed);
                std::thread::sleep(std::time::Duration::from_millis(20));
            }
        });
        let solution = solver.solve(&[frequency_hz]).remove(0);
        running.store(false, Relaxed);
        solution.unwrap()
    });
    let d = &solution.diagnostics;
    let MethodReason::DirectFits {
        needed_bytes,
        free_bytes,
    } = d.method.reason
    else {
        panic!("{label}: {}", d.method);
    };
    let held = budget - free_bytes;
    let growth = peak.into_inner().saturating_sub(held);
    eprintln!(
        "RFQ memory {label}: {} unknowns, estimate {:.2} GB, measured growth {:.2} GB on top of {:.2} GB held; assembly {:.1}, solve {:.1}, recovery {:.1} s, {:?}",
        d.unknowns,
        needed_bytes as f64 / 1e9,
        growth as f64 / 1e9,
        held as f64 / 1e9,
        d.assembly_s,
        d.solve_s,
        d.recovery_s,
        d.factors
    );
    (needed_bytes, growth)
}

/// The estimate has to bound the growth of the process. Run each case in a process of its own:
/// memory the allocator keeps from an earlier case hides growth.
fn check_estimate(label: &str, problem: &FullWaveProblem, frequency_hz: f64, method: LinearMethod) {
    let (estimate, growth) = estimate_and_growth(label, problem, frequency_hz, method);
    assert!(
        growth <= estimate,
        "{growth} bytes above the estimate {estimate}"
    );
}

fn check_patch_estimate(edge: f64, method: LinearMethod) {
    let mesh = PatchMesh {
        edge,
        ..PatchMesh::BASE
    };
    check_estimate(
        &format!("patch {} mm", edge * 1e3),
        &mesh.problem(),
        9.4e9,
        method,
    );
}

#[test]
#[ignore = "qualification: memory estimate, 0.5 million unknowns, single precision"]
fn memory_estimate_bounds_the_peak_of_a_patch() {
    check_patch_estimate(0.3e-3, LinearMethod::AutoMixedPrecision);
}

#[test]
#[ignore = "qualification: memory estimate, 0.9 million unknowns, single precision"]
fn memory_estimate_bounds_the_peak_of_a_finer_patch() {
    check_patch_estimate(0.15e-3, LinearMethod::AutoMixedPrecision);
}

#[test]
#[ignore = "qualification: memory estimate, 1.3 million unknowns, double precision"]
fn memory_estimate_bounds_the_peak_in_double_precision() {
    check_patch_estimate(0.1e-3, LinearMethod::Auto);
}

#[test]
#[ignore = "qualification: memory estimate, 3.7 million unknowns, single precision"]
fn memory_estimate_bounds_the_peak_of_an_installed_antenna() {
    let problem = super::phone::PhoneMesh::INSTALLED.problem();
    check_estimate("phone", &problem, 5.5e9, LinearMethod::AutoMixedPrecision);
}

#[test]
#[ignore = "qualification: memory estimate, 3.7 million unknowns, double precision"]
fn memory_estimate_bounds_the_peak_of_an_installed_antenna_in_double_precision() {
    let problem = super::phone::PhoneMesh::INSTALLED.problem();
    check_estimate(
        "phone in double precision",
        &problem,
        5.5e9,
        LinearMethod::Auto,
    );
}
