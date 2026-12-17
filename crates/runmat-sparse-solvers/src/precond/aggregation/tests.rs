use super::*;
use crate::csr::TripletBuilder;
use crate::krylov::{gmres, GmresOptions, KrylovOptions, PreconditionerSide};
use crate::testutil::convection_diffusion3d;

fn iterations(a: &CsrMatrix<f64>, pre: &dyn Preconditioner<f64>) -> usize {
    let b = (0..a.nrows())
        .map(|i| 1.0 + (i % 7) as f64)
        .collect::<Vec<_>>();
    let mut x = vec![0.0; b.len()];
    let report = gmres(
        a,
        Some(pre),
        &b,
        &mut x,
        &KrylovOptions {
            rtol: 1e-8,
            max_iterations: 600,
            ..Default::default()
        },
        &GmresOptions {
            restart: 600,
            side: PreconditionerSide::Right,
            ..Default::default()
        },
        SolveControl::NONE,
    )
    .unwrap();
    assert!(report.relative_residual <= 1e-8, "{report:?}");
    report.iterations
}

/// Small subdomains, so the one-level smoother's subdomain count grows with the problem as it
/// does on a large mesh.
fn options() -> AggregationOptions {
    AggregationOptions {
        subdomain_rows: 512,
        coarse_rows: 256,
        ..AggregationOptions::default()
    }
}

fn one_level(a: &CsrMatrix<f64>, o: &AggregationOptions) -> AdditiveSchwarz<f64> {
    smoother(a.as_ref(), true, o, SolveControl::NONE).unwrap()
}

// On convection–diffusion at a fixed Péclet number, the one-level partitioned ILUT needs more
// iterations as the mesh and its subdomain count grow; the aggregation multigrid stays nearly
// flat and ends well ahead.
#[test]
fn aggregation_multigrid_iterations_stay_flat_on_convection_diffusion() {
    let o = options();
    let mut multigrid = Vec::new();
    let mut single = Vec::new();
    for n in [12, 20, 32] {
        let a = convection_diffusion3d(n, 100.0);
        let mg = AggregationMultigrid::new(a.as_ref(), &o, SolveControl::NONE).unwrap();
        let stats = mg.statistics().clone();
        multigrid.push(iterations(&a, &mg));
        single.push(iterations(&a, &one_level(&a, &o)));
        eprintln!(
            "n={n} rows={:?} complexity={:.2} multigrid={} one-level={}",
            stats.level_rows,
            stats.operator_complexity,
            multigrid.last().unwrap(),
            single.last().unwrap()
        );
        assert!(stats.operator_complexity < 1.6, "{stats:?}");
    }
    assert!(
        multigrid[2] <= multigrid[0] + multigrid[0] / 2 + 3,
        "{multigrid:?}"
    );
    assert!(2 * multigrid[2] <= single[2], "{multigrid:?} vs {single:?}");
}

// Convection-dominated (cell Péclet about 10 on the finest grid): the hierarchy still helps.
#[test]
fn aggregation_multigrid_handles_strong_convection() {
    let o = options();
    let mut multigrid = Vec::new();
    for n in [16, 32] {
        let a = convection_diffusion3d(n, 10.0 * n as f64);
        let mg = AggregationMultigrid::new(a.as_ref(), &o, SolveControl::NONE).unwrap();
        multigrid.push(iterations(&a, &mg));
        let single = iterations(&a, &one_level(&a, &o));
        eprintln!(
            "n={n} multigrid={} one-level={single}",
            multigrid.last().unwrap()
        );
        assert!(
            *multigrid.last().unwrap() <= single,
            "{multigrid:?} {single}"
        );
    }
    assert!(multigrid[1] <= 2 * multigrid[0] + 3, "{multigrid:?}");
}

/// Three velocity-like components of one scalar operator, coupled weakly cell by cell (the
/// shape of a linearized momentum block, component-major).
fn three_components(a: &CsrMatrix<f64>, coupling: f64) -> CsrMatrix<f64> {
    let n = a.nrows();
    let mut builder = TripletBuilder::new(3 * n, 3 * n);
    for k in 0..3 {
        for row in 0..n {
            let (cols, vals) = a.as_ref().row(row);
            for (&col, &v) in cols.iter().zip(vals) {
                builder.push(k * n + row, k * n + col, v);
            }
            let other = (k + 1) % 3;
            builder.push(
                k * n + row,
                other * n + row,
                coupling * a.as_ref().get(row, row),
            );
        }
    }
    builder.build()
}

// The components share their aggregates and the coarse levels keep the component-major
// layout; the vector operator converges about as fast as its scalar component.
#[test]
fn aggregation_multigrid_aggregates_components_together() {
    let scalar = convection_diffusion3d(16, 100.0);
    let vector = three_components(&scalar, 0.05);
    let o = options();
    let scalar_mg = AggregationMultigrid::new(scalar.as_ref(), &o, SolveControl::NONE).unwrap();
    let vector_mg = AggregationMultigrid::new(
        vector.as_ref(),
        &AggregationOptions {
            components: 3,
            subdomain_rows: 3 * o.subdomain_rows,
            coarse_rows: 3 * o.coarse_rows,
            ..o.clone()
        },
        SolveControl::NONE,
    )
    .unwrap();
    let (s, v) = (scalar_mg.statistics(), vector_mg.statistics());
    for (sr, vr) in s.level_rows.iter().zip(&v.level_rows) {
        assert_eq!(3 * sr, *vr, "{s:?} vs {v:?}");
    }
    let (si, vi) = (
        iterations(&scalar, &scalar_mg),
        iterations(&vector, &vector_mg),
    );
    eprintln!("scalar {si}, vector {vi}");
    assert!(vi <= 2 * si + 4, "{vi} vs {si}");
}

#[test]
fn aggregation_multigrid_is_identical_for_every_thread_count() {
    let a = convection_diffusion3d(20, 200.0);
    let r = (0..a.nrows())
        .map(|i| ((i * 37) % 11) as f64 - 5.0)
        .collect::<Vec<_>>();
    let apply = |threads: usize| {
        par::with_threads(threads, || {
            let mg = AggregationMultigrid::new(a.as_ref(), &options(), SolveControl::NONE).unwrap();
            let mut z = vec![0.0; r.len()];
            mg.apply(&r, &mut z).unwrap();
            z
        })
    };
    let one = apply(1);
    for threads in [2, 4] {
        let z = apply(threads);
        assert!(
            one.iter().zip(&z).all(|(a, b)| a.to_bits() == b.to_bits()),
            "{threads} threads"
        );
    }
}

// Two pairwise passes on a 1-D chain make aggregates of four nodes; strongly diagonally
// dominant nodes stay out of the coarse space.
#[test]
fn pairwise_passes_build_aggregates_of_four() {
    let n = 64;
    let mut builder = TripletBuilder::new(n, n);
    for i in 0..n {
        let diagonal = if i == 10 { 1e3 } else { 2.0 };
        builder.push(i, i, diagonal);
        if i > 0 {
            builder.push(i, i - 1, -1.0);
        }
        if i + 1 < n {
            builder.push(i, i + 1, -1.0);
        }
    }
    let a = builder.build();
    let (of_node, count) = pairing::aggregate_nodes(
        a.as_ref(),
        1,
        Pairing {
            strength: 0.25,
            passes: 2,
            dominance: 5.0,
        },
    )
    .unwrap();
    assert_eq!(of_node[10], OUTSIDE);
    assert!((16..=20).contains(&count), "{count}");
    let mut sizes = vec![0usize; count];
    of_node
        .iter()
        .filter(|&&c| c != OUTSIDE)
        .for_each(|&c| sizes[c] += 1);
    assert!(sizes.iter().all(|&s| (1..=4).contains(&s)), "{sizes:?}");
}
