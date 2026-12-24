//! A pressure combined with another load, where the direction of the pressure decides the stress.
//!
//! A pressure alone gives the same von Mises stress whichever way it acts, because reversing every
//! load reverses every stress component. In combination it does not: a bar under the axial tension
//! `T` with the pressure `p` on its four sides carries `sigma = diag(T, -p, -p)`, whose von Mises
//! stress is `T + p`. If the pressure pulled on the sides the stress would be `|T - p|`, which is
//! zero for the equal loads used here.
use crate::{
    fixtures::FixtureExcitationKind, ComputeBackend, LinearStaticSolveOptions,
    FEA_FIELD_STRUCTURAL_DISPLACEMENT, FEA_FIELD_STRUCTURAL_STRESS, FEA_FIELD_STRUCTURAL_VON_MISES,
};

use super::column_buckling::{
    column_mesh, loaded_column_model, LENGTH_M, POISSON_RATIO, THICKNESS_M, WIDTH_M,
    YOUNGS_MODULUS_PA,
};

const TENSION_PA: f64 = 50.0e6;
const PRESSURE_PA: f64 = 50.0e6;
const SIDES: [&str; 4] = [
    "column_y_min",
    "column_y_max",
    "column_z_min",
    "column_z_max",
];

#[test]
fn side_pressure_adds_to_axial_tension_in_the_von_mises_stress() {
    let mesh = column_mesh();
    let mut loads = vec![(
        "column_x_max",
        FixtureExcitationKind::Traction([TENSION_PA, 0.0, 0.0]),
    )];
    loads.extend(SIDES.map(|side| (side, FixtureExcitationKind::Pressure(PRESSURE_PA))));
    let model = loaded_column_model(&mesh, &loads);
    let run = crate::run_linear_static_with_options(
        &model,
        ComputeBackend::Cpu,
        LinearStaticSolveOptions {
            solver_mesh: Some(mesh.clone()),
            require_solver_mesh_for_solid: true,
            ..LinearStaticSolveOptions::default()
        },
    )
    .unwrap();
    let field = |id| run.field(id).unwrap().as_host_f64().unwrap();

    // The fixed base restrains the sideways strain, a self-balanced disturbance that dies out
    // within about one width (0.1 m). Between a quarter and three quarters of the length the
    // state is uniform; 0.5 % allows for what is left of the disturbance on this mesh.
    const RELATIVE: f64 = 5.0e-3;
    let projection = crate::topology::AnalysisProjection::derive(&mesh).unwrap();
    let uniform = |x: f64| (0.25 * LENGTH_M..=0.75 * LENGTH_M).contains(&x);
    let expected = [TENSION_PA, -PRESSURE_PA, -PRESSURE_PA, 0.0, 0.0, 0.0];
    let von_mises = TENSION_PA + PRESSURE_PA;
    let mut checked = 0;
    for ((element, sigma), actual) in projection
        .elements
        .iter()
        .zip(field(FEA_FIELD_STRUCTURAL_STRESS).chunks_exact(6))
        .zip(field(FEA_FIELD_STRUCTURAL_VON_MISES))
        .filter(|((element, _), _)| uniform(element.centroid_m[0]))
    {
        checked += 1;
        for (component, (value, expected)) in sigma.iter().zip(expected).enumerate() {
            assert!(
                (value - expected).abs() <= RELATIVE * von_mises,
                "stress component {component} is {value} Pa against {expected} Pa at {:?}",
                element.centroid_m
            );
        }
        assert!(
            (actual / von_mises - 1.0).abs() <= RELATIVE,
            "von Mises stress {actual} Pa against {von_mises} Pa at {:?}",
            element.centroid_m
        );
    }
    assert!(checked > 500, "only {checked} elements were checked");

    // Hooke's law: the sides move inward by the strain (-p + nu p - nu T) / E, and the bar
    // lengthens by (T + 2 nu p) / E.
    let sideways = (-PRESSURE_PA + POISSON_RATIO * (PRESSURE_PA - TENSION_PA)) / YOUNGS_MODULUS_PA;
    let axial = (TENSION_PA + 2.0 * POISSON_RATIO * PRESSURE_PA) / YOUNGS_MODULUS_PA;
    let displacement = field(FEA_FIELD_STRUCTURAL_DISPLACEMENT);
    let at = |target: [f64; 3]| {
        let node = mesh
            .topology
            .nodes
            .iter()
            .position(|node| {
                node.coordinates_m
                    .canonical_value()
                    .iter()
                    .zip(target)
                    .all(|(actual, expected)| (actual - expected).abs() < 1.0e-9)
            })
            .expect("the box mesh has a node at this grid point");
        &displacement[3 * node..3 * node + 3]
    };
    let (y, z) = (0.5 * WIDTH_M, 0.5 * THICKNESS_M);
    let x = 0.5 * LENGTH_M;
    let close = |actual: f64, expected: f64, what: &str| {
        assert!(
            (actual / expected - 1.0).abs() <= RELATIVE,
            "{what}: {actual} m against {expected} m"
        );
    };
    let across_width = at([x, WIDTH_M, z])[1] - at([x, 0.0, z])[1];
    let across_thickness = at([x, y, THICKNESS_M])[2] - at([x, y, 0.0])[2];
    let along = at([0.75 * LENGTH_M, y, z])[0] - at([0.25 * LENGTH_M, y, z])[0];
    close(across_width, sideways * WIDTH_M, "width change");
    close(across_thickness, sideways * THICKNESS_M, "thickness change");
    close(along, axial * 0.5 * LENGTH_M, "lengthening");
}
