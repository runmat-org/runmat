//! Sweeps against separate single-frequency solves.
use super::super::*;
use super::patch::PatchMesh;

/// Largest difference of any S entry or input impedance (relative) between two solutions.
fn difference(a: &FullWaveSolution, b: &FullWaveSolution) -> f64 {
    let s = adaptive::largest_difference(&a.s, &b.s);
    let z = a.input_impedance_ohm.iter().zip(&b.input_impedance_ohm);
    z.map(|(a, b)| (a - b).norm() / b.norm()).fold(s, f64::max)
}

/// The point that is not a number stands for any frequency whose solve fails.
#[test]
fn a_sweep_matches_single_solves_and_survives_a_failed_frequency() {
    let wall = WaveBoundary::Impedance {
        surface_impedance_ohm: surface_impedance_of_conductor(5.8e7, 1.0, 10e9),
    };
    let filling = WaveMaterial::dielectric(1.5, 0.01);
    let problem = super::loss::wr90(6.0, 40e-3, wall, filling);
    let band = [9.0e9, 9.5e9, f64::NAN, 10.0e9, 10.5e9, 8.5e9];
    for method in [LinearMethod::Direct, LinearMethod::Iterative] {
        let options = SweepOptions {
            method,
            ..SweepOptions::default()
        };
        let mut solver = FrequencySolver::new(&problem, options).unwrap();
        let points = solver.solve(&band);
        assert_eq!(points.len(), band.len());
        for (point, &frequency) in points.iter().zip(&band) {
            if frequency.is_nan() {
                assert!(matches!(point, Err(FullWaveError::InvalidInput(_))));
                continue;
            }
            let point = point.as_ref().unwrap();
            let single = solve_with(&problem, frequency, method).unwrap();
            let error = difference(point, &single);
            assert!(error < 1e-7, "{method:?} {frequency:e}: {error:e}");
            assert_eq!(point.frequency_hz, frequency);
            assert!(point.diagnostics.worst_relative_residual <= 1e-8);
        }
        // Every frequency used the pattern and the analyses of the first.
        let runs = solver.reuse().analyses();
        assert_eq!(runs, solver.reuse().blocks());
    }
}

/// Ranks joined over TCP as they are on separate machines. The point that is not a number
/// fails on its rank.
fn over_tcp(
    problem: &FullWaveProblem,
    frequencies: &[f64],
    ranks: usize,
) -> Vec<PerFrequency<FullWaveSweepPoint>> {
    use runmat_analysis_distributed::{TcpCommunicator, TcpRendezvous};
    let host = std::net::IpAddr::from([127, 0, 0, 1]);
    let token = 7;
    let meeting = TcpRendezvous::bind((host, 0).into(), token).unwrap();
    let address = meeting.address().unwrap();
    std::thread::scope(|scope| {
        let workers: Vec<_> = (0..ranks)
            .map(|rank| {
                scope.spawn(move || {
                    let (mut comm, _control) =
                        TcpCommunicator::connect(address, token, rank, ranks, host).unwrap();
                    let options = SweepOptions::default();
                    sweep_on_communicator(problem, frequencies, options, &mut comm).unwrap()
                })
            })
            .collect();
        let _controls = meeting.accept_ranks(ranks).unwrap();
        workers.into_iter().map(|w| w.join().unwrap()).collect()
    })
}

#[test]
fn a_sweep_over_ranks_matches_one_machine_and_keeps_the_other_points() {
    use super::transmission_line::{line, End};
    let problem = line(2, 12.0, 0.6, End::Pml(6));
    let wave = SPEED_OF_LIGHT_M_PER_S;
    let frequencies = [0.8 * wave, 0.9 * wave, wave, f64::NAN, 1.2 * wave];
    let local = sweep(&problem, &frequencies, SweepOptions::default()).unwrap();
    for ranks in [1, 2, 3] {
        for rank in over_tcp(&problem, &frequencies, ranks) {
            assert_eq!(rank.len(), frequencies.len());
            for (k, (point, single)) in rank.iter().zip(&local).enumerate() {
                if k == 3 {
                    assert!(matches!(point, Err(FullWaveError::Solve(_))));
                    continue;
                }
                let (point, single) = (point.as_ref().unwrap(), single.as_ref().unwrap());
                assert_eq!(point.frequency_hz, frequencies[k]);
                assert_eq!(point.diagnostics.ranks, ranks);
                let (x, y) = (point.s[0][0], single.s[0][0]);
                assert!((x - y).norm() <= 1e-12 * y.norm().max(1e-30), "{x} vs {y}");
            }
        }
    }
}

/// 21 frequencies around the resonance. The first and last points and the middle are
/// compared with separate solves by the `reference` method.
fn measure(label: &str, problem: &FullWaveProblem, band: [f64; 2], reference: LinearMethod) {
    let points = 21;
    let frequencies: Vec<f64> = (0..points)
        .map(|k| band[0] + (band[1] - band[0]) * k as f64 / (points - 1) as f64)
        .collect();
    let started = runmat_time::Instant::now();
    let mut solver = FrequencySolver::new(problem, SweepOptions::default()).unwrap();
    let swept = solver.solve(&frequencies);
    let wall = started.elapsed().as_secs_f64();
    let swept: Vec<FullWaveSolution> = swept.into_iter().map(Result::unwrap).collect();
    let mut worst = 0.0_f64;
    for k in [0, points / 2, points - 1] {
        let single = solve_with(problem, frequencies[k], reference).unwrap();
        worst = worst.max(difference(&swept[k], &single));
        let (a, b) = (&swept[k].diagnostics, &single.diagnostics);
        eprintln!(
            "RFQ sweep {label} point {k}: assembly {:.1} s, solve {:.1} s, recovery {:.1} s on {} threads in {} lanes; alone {:.1}, {:.1}, {:.1} s on {}",
            a.assembly_s, a.solve_s, a.recovery_s, a.threads, a.lanes,
            b.assembly_s, b.solve_s, b.recovery_s, b.threads
        );
    }
    eprintln!(
        "RFQ sweep {label}: {points} points in {wall:.1} s, {:.1} points per hour, {} unknowns, at most {:.1} GB per point, worst difference from single solves {worst:.1e}",
        points as f64 * 3600.0 / wall,
        swept[0].diagnostics.unknowns,
        solver.point_bytes() as f64 / 1e9
    );
    assert!(worst < 1e-6);
}

#[test]
#[ignore = "qualification: 21-point sweep of a patch antenna against single solves"]
fn patch_sweep_matches_single_solves() {
    let mesh = PatchMesh {
        edge: 0.3e-3,
        ..PatchMesh::BASE
    };
    measure(
        "patch",
        &mesh.problem(),
        [9.0e9, 9.8e9],
        LinearMethod::Direct,
    );
}

#[test]
#[ignore = "qualification: 21-point sweep of an installed antenna, 3.7 million unknowns"]
fn installed_antenna_sweep_matches_single_solves() {
    let problem = super::phone::PhoneMesh::INSTALLED.problem();
    measure("phone", &problem, [5.15e9, 5.85e9], LinearMethod::Auto);
}
