use super::*;
use crate::topology::{AnalysisProjection, FiniteVolumeProjectionPolicy};
use runmat_meshing_core::fixtures;

struct Bar {
    topology: FiniteVolumeTopology,
    pattern: SparsePattern,
}

/// Unit cube, `axial` cells along x and `lateral` across.
fn bar_with(axial: usize, lateral: usize) -> Bar {
    let mesh = fixtures::slab_bar_mesh(axial, lateral);
    let source = AnalysisProjection::derive(&mesh).unwrap();
    let topology =
        FiniteVolumeTopology::derive(&source, FiniteVolumeProjectionPolicy::default()).unwrap();
    let pattern = cell_pattern(&topology).unwrap();
    Bar { topology, pattern }
}

fn bar(axial: usize) -> Bar {
    bar_with(axial, 2)
}

/// Faces at x = 0 and x = 1 take the two values; every other boundary face is zero-gradient.
fn ends(topology: &FiniteVolumeTopology, left: f64, right: f64) -> Vec<ScalarFace> {
    topology
        .faces
        .iter()
        .map(|face| match face.neighbor {
            Some(_) => ScalarFace::Interior,
            None if face.centroid_m[0].abs() < 1e-12 => ScalarFace::Value(left),
            None if (face.centroid_m[0] - 1.0).abs() < 1e-12 => ScalarFace::Value(right),
            None => ScalarFace::ZeroGradient { inflow: 0.0 },
        })
        .collect()
}

fn uniform_flux(topology: &FiniteVolumeTopology, speed: f64) -> Vec<f64> {
    topology
        .faces
        .iter()
        .map(|f| speed * f.owner_area_vector_m2[0])
        .collect()
}

#[test]
fn convection_diffusion_matches_the_exponential_layer_under_refinement() {
    // ρ = 1, U = 2, Γ = 1: Pe = 2, φ = (e^{2x} − 1)/(e² − 1).
    let exact = |x: f64| ((2.0 * x).exp() - 1.0) / (2.0f64.exp() - 1.0);
    let mut errors = Vec::new();
    // Refined in every direction: the skewed tetrahedra need the non-orthogonal correction
    // with a consistent gradient for the error to fall.
    for n in [4, 8, 16] {
        let b = bar_with(n, n);
        let t = &b.topology;
        let flux = uniform_flux(t, 2.0);
        let gamma = vec![1.0; t.faces.len()];
        let faces = ends(t, 0.0, 1.0);
        let zero = vec![0.0; t.cells.len()];
        let transport = ScalarTransport {
            topology: t,
            pattern: &b.pattern,
            face_mass_flux: &flux,
            face_diffusivity: &gamma,
            faces: &faces,
            source_constant: &zero,
            source_linear: &zero,
            fixed: &[],
            previous_gradient: None,
        };
        // Deferred correction: re-assemble with the previous iterate's gradient until the
        // non-orthogonal remainder stops changing the solution.
        let mut phi = zero.clone();
        let mut system = transport.assemble(1.0, &zero).unwrap();
        for _ in 0..30 {
            let gradient = cell_gradient(t, &phi, &faces).unwrap();
            let corrected = ScalarTransport {
                previous_gradient: Some(&gradient),
                ..transport
            };
            system = corrected.assemble(1.0, &phi).unwrap();
            phi = system.solve(&phi, 1e-12, 500, None).unwrap().0;
        }
        assert!(system.relative_residual(&phi).unwrap() < 1e-9);
        let error = t
            .cells
            .iter()
            .zip(&phi)
            .map(|(c, v)| (v - exact(c.centroid_m[0])).abs())
            .fold(0.0, f64::max);
        errors.push(error);
    }
    // First-order upwind: the error falls about in proportion to the cell size.
    assert!(errors[2] < 0.02, "{errors:?}");
    assert!(
        errors[1] < 0.75 * errors[0] && errors[2] < 0.75 * errors[1],
        "{errors:?}"
    );
}

#[test]
fn positive_sources_and_inflow_keep_the_scalar_positive_despite_a_mass_defect() {
    let b = bar(24);
    let t = &b.topology;
    // A strongly convective flux with a deliberate, cell-alternating continuity defect.
    let flux = t
        .faces
        .iter()
        .enumerate()
        .map(|(f, face)| {
            50.0 * face.owner_area_vector_m2[0] * (1.0 + 0.3 * ((f % 7) as f64 - 3.0) / 3.0)
        })
        .collect::<Vec<_>>();
    let gamma = vec![1e-3; t.faces.len()];
    let faces = t
        .faces
        .iter()
        .map(|face| match face.neighbor {
            Some(_) => ScalarFace::Interior,
            None => ScalarFace::ZeroGradient { inflow: 0.5 },
        })
        .collect::<Vec<_>>();
    let source_constant = t
        .cells
        .iter()
        .map(|c| c.centroid_m[1] * 3.0)
        .collect::<Vec<_>>();
    let source_linear = vec![-2.0; t.cells.len()];
    let fixed = [(0, 0.25)];
    let transport = ScalarTransport {
        topology: t,
        pattern: &b.pattern,
        face_mass_flux: &flux,
        face_diffusivity: &gamma,
        faces: &faces,
        source_constant: &source_constant,
        source_linear: &source_linear,
        fixed: &fixed,
        previous_gradient: None,
    };
    let start = vec![1.0; t.cells.len()];
    let system = transport.assemble(0.7, &start).unwrap();
    // The assembled matrix is an M-matrix.
    let csr = CsrArrays::of(&system.matrix);
    let view = csr.view();
    for row in 0..view.nrows() {
        let (columns, values) = view.row(row);
        for (column, value) in columns.iter().zip(values) {
            if *column == row {
                assert!(*value > 0.0);
            } else {
                assert!(*value <= 0.0);
            }
        }
    }
    let (phi, _) = system.solve(&start, 1e-12, 500, None).unwrap();
    assert!(
        phi.iter().all(|v| *v > 0.0),
        "minimum {}",
        phi.iter().fold(f64::INFINITY, |a, b| a.min(*b))
    );
    assert_eq!(phi[0], 0.25);
}

#[test]
fn invalid_signs_are_refused() {
    let b = bar(4);
    let t = &b.topology;
    let flux = uniform_flux(t, 1.0);
    let gamma = vec![1.0; t.faces.len()];
    let faces = ends(t, 0.0, 1.0);
    let zero = vec![0.0; t.cells.len()];
    let positive_sink = vec![1.0; t.cells.len()];
    let transport = ScalarTransport {
        topology: t,
        pattern: &b.pattern,
        face_mass_flux: &flux,
        face_diffusivity: &gamma,
        faces: &faces,
        source_constant: &zero,
        source_linear: &positive_sink,
        fixed: &[],
        previous_gradient: None,
    };
    assert!(matches!(
        transport.assemble(1.0, &zero),
        Err(ScalarTransportError::Invalid(_))
    ));
}

/// A fixed cell whose value is many orders above the transported field (a wall-law ω beside a
/// free-stream ω) must not set the scale of the solve: the transported cells reach the same
/// accuracy as without it, and none is driven negative.
#[test]
fn a_large_fixed_value_leaves_the_transported_cells_resolved() {
    let b = bar_with(8, 2);
    let t = &b.topology;
    let flux = uniform_flux(t, 1e-3);
    let gamma = vec![1e-9; t.faces.len()];
    let faces = ends(t, 1.0, 1.0);
    let source_constant = vec![1e-3; t.cells.len()];
    let source_linear = vec![-1e-3; t.cells.len()];
    let solve = |fixed: &[(usize, f64)]| {
        let transport = ScalarTransport {
            topology: t,
            pattern: &b.pattern,
            face_mass_flux: &flux,
            face_diffusivity: &gamma,
            faces: &faces,
            source_constant: &source_constant,
            source_linear: &source_linear,
            fixed,
            previous_gradient: None,
        };
        let start = vec![1.0; t.cells.len()];
        let system = transport.assemble(1.0, &start).unwrap();
        system.solve(&start, 1e-10, 500, None).unwrap().0
    };
    // The far end cell is fixed at 1e8; the cells upstream of it see it only through their
    // own rows' convection (upwind), so they keep the free solution.
    let last = (0..t.cells.len())
        .max_by(|a, b| t.cells[*a].centroid_m[0].total_cmp(&t.cells[*b].centroid_m[0]))
        .unwrap();
    let free = solve(&[]);
    let pinned = solve(&[(last, 1e8)]);
    assert_eq!(pinned[last], 1e8);
    for c in 0..t.cells.len() {
        if t.cells[c].centroid_m[0] < 0.5 {
            assert!(
                (pinned[c] - free[c]).abs() <= 1e-6 * free[c].abs(),
                "cell {c}: {} against {}",
                pinned[c],
                free[c]
            );
        }
    }
}

/// A large deferred non-orthogonal correction (a steep gradient beside a wall-law cell) can
/// make a cell's explicit right side negative; the assembled solve still stays positive.
#[test]
fn a_steep_deferred_correction_keeps_the_solution_positive() {
    let b = bar_with(4, 4);
    let t = &b.topology;
    let flux = uniform_flux(t, 0.0);
    let gamma = vec![1.0; t.faces.len()];
    let faces = ends(t, 1e-3, 1e-3);
    let source_constant = vec![0.0; t.cells.len()];
    let source_linear = vec![-1.0; t.cells.len()];
    let gradient = t
        .cells
        .iter()
        .map(|c| {
            let s = if c.centroid_m[1] > 0.5 { 1e4 } else { -1e4 };
            [s, -s, s]
        })
        .collect::<Vec<_>>();
    let transport = ScalarTransport {
        topology: t,
        pattern: &b.pattern,
        face_mass_flux: &flux,
        face_diffusivity: &gamma,
        faces: &faces,
        source_constant: &source_constant,
        source_linear: &source_linear,
        fixed: &[],
        previous_gradient: Some(&gradient),
    };
    let start = vec![1e-3; t.cells.len()];
    let system = transport.assemble(0.8, &start).unwrap();
    let (phi, _) = system.solve(&start, 1e-12, 500, None).unwrap();
    let minimum = phi.iter().fold(f64::INFINITY, |a, b| a.min(*b));
    assert!(minimum > 0.0, "minimum {minimum}");
}
