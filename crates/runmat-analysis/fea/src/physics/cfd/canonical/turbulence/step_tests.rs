//! Backward-facing step of Driver and Seegmiller (AIAA J. 23(2), 1985): step height h, inlet
//! channel 8h (expansion ratio 1.125), Re_h = U h/ν = 37 500, measured reattachment
//! x_r/h = 6.26 ± 0.10. Planar flow on a one-cell-deep span between symmetry planes, with
//! one-seventh power-law boundary layers of thickness 1.5h on both inlet walls at x = −4h.
use super::super::qualification::fixture::{self, Fixture, ReferenceCase};
use super::super::*;
use crate::topology::{AnalysisProjection, FiniteVolumeTopology};
use runmat_analysis_core::*;
use runmat_meshing_core::{fixtures, PersistentEntityId, PersistentEntityKind};

const H: f64 = 0.0127;
const DENSITY: f64 = 1.205;
const VISCOSITY: f64 = 1.81e-5;
const RE_H: f64 = 37_500.0;
const INLET_X: f64 = -4.0 * H;
const OUTLET_X: f64 = 30.0 * H;
const TOP: f64 = 9.0 * H;
const BOUNDARY_LAYER: f64 = 1.5 * H;

fn entity(name: &str) -> PersistentEntityId {
    fixtures::fixture_entity(PersistentEntityKind::Face, name)
}

/// `count` intervals on [a, b] refined toward both ends, the end intervals `first` of the
/// half-length.
fn two_sided(a: f64, b: f64, count: usize, first: f64) -> Vec<f64> {
    let half = count / 2;
    let side = fixtures::geometric_spacing(half, first);
    let mid = 0.5 * (a + b);
    let mut out = side.iter().map(|s| a + s * (mid - a)).collect::<Vec<_>>();
    out.extend(side.iter().rev().skip(1).map(|s| b - s * (b - mid)));
    out
}

fn step() -> (Fixture, f64) {
    let speed = RE_H * VISCOSITY / (DENSITY * H);
    let upstream = fixtures::geometric_spacing(24, 0.01);
    let mut xs = upstream
        .iter()
        .rev()
        .map(|s| -s * INLET_X.abs())
        .collect::<Vec<_>>();
    let downstream = fixtures::geometric_spacing(120, 0.002);
    xs.extend(downstream.iter().skip(1).map(|s| s * OUTLET_X));
    let mut ys = two_sided(0.0, H, 24, 0.02);
    ys.extend(two_sided(H, TOP, 56, 0.004).into_iter().skip(1));
    let section = fixtures::grid_section(
        &xs,
        &ys,
        |c| c[0] > 0.0 || c[1] > H,
        |m| {
            if (m[0] - INLET_X).abs() < 1e-12 {
                "inlet".into()
            } else if (m[0] - OUTLET_X).abs() < 1e-12 {
                "outlet".into()
            } else {
                "wall".into()
            }
        },
    );
    let mut mesh = fixtures::extruded_mesh(&section, &[0.0, 0.5 * H], "side", "side");
    for face in &mut mesh.topology.boundary_faces {
        if face.provenance[0] == entity("inlet") {
            face.provenance = vec![entity(&format!("inlet-{}", face.face_id))];
        }
    }
    mesh.seal_canonical_digest().unwrap();
    let source = AnalysisProjection::derive(&mesh).unwrap();
    let topology = FiniteVolumeTopology::derive(&source, fixture::geometry_policy()).unwrap();
    let mut constraints = Vec::new();
    for f in source
        .boundary_faces
        .iter()
        .filter(|f| (f.centroid_m[0] - INLET_X).abs() < 1e-12)
    {
        let y = f.centroid_m[1];
        let wall = (y - H).min(TOP - y);
        let u = speed * (wall / BOUNDARY_LAYER).clamp(0.0, 1.0).powf(1.0 / 7.0);
        let name = format!("inlet-{}", f.face_id);
        let mut target = RegionTarget::boundary(name.clone());
        target.bind_resolved_entities(vec![entity(&name)]).unwrap();
        constraints.push(FluidConstraint {
            constraint_id: name,
            kind: FluidConstraintKind::PrescribedVelocity {
                target,
                value: PrescribedValue::Constant([u, 0.0, 0.0].map(Velocity::new)),
            },
        });
    }
    let wall: fn(RegionTarget) -> FluidConstraintKind =
        |target| FluidConstraintKind::NoSlipWall { target };
    let side: fn(RegionTarget) -> FluidConstraintKind =
        |target| FluidConstraintKind::Symmetry { target };
    for (name, kind) in [("wall", wall), ("side", side)] {
        let mut target = RegionTarget::boundary(name.to_string());
        target.bind_resolved_entities(vec![entity(name)]).unwrap();
        constraints.push(FluidConstraint {
            constraint_id: name.into(),
            kind: kind(target),
        });
    }
    let mut outlet = RegionTarget::boundary("outlet".to_string());
    outlet
        .bind_resolved_entities(vec![entity("outlet")])
        .unwrap();
    let mut material = fixture::material();
    material.density = MassDensity::new(DENSITY);
    material.dynamic_viscosity = DynamicViscosity::new(VISCOSITY);
    let mut policy = fixture::policy();
    policy.physical_relative_tolerance = 1e-8;
    policy.maximum_outer_iterations = 6000;
    policy.maximum_resident_bytes = None;
    policy.maximum_operator_work = None;
    policy.maximum_authority_items = 1_000_000;
    policy.gmres_restart = 128;
    policy.linear_relative_tolerance = 1e-9;
    if super::tests::driver() == PressureVelocityCoupling::Segregated {
        // SIMPLE inner solves only reduce the current defect; the outer acceptance stays 1e-8.
        policy.linear_relative_tolerance = 1e-3;
        policy.pressure_velocity_coupling = PressureVelocityCoupling::Segregated;
        policy.maximum_outer_iterations = 20_000;
    }
    let fixture = Fixture {
        mesh,
        source,
        topology,
        constraints,
        operators: vec![AnalysisBoundary {
            boundary_id: "outlet".into(),
            target: outlet,
            operator: BoundaryOperator::FluidOutletPressure {
                value: PrescribedValue::Constant(Pressure::new(0.0)),
            },
        }],
        signals: Vec::new(),
        actions: Vec::new(),
        material,
        policy,
        reference: ReferenceCase::Couette,
        rotated: false,
        turbulence: Some(FluidTurbulence {
            model: TurbulenceModel::KOmegaSst,
            inlet_intensity: 0.01,
            inlet_length_scale: InletLengthScale::Length {
                metres: 0.1 * BOUNDARY_LAYER,
            },
        }),
    };
    (fixture, speed)
}

/// Reattachment: the last sign change of the floor cells' streamwise velocity from backward
/// to forward, interpolated linearly between cell centroids.
fn reattachment(f: &Fixture, velocity: &[[f64; 3]]) -> f64 {
    let mut floor = f
        .topology
        .faces
        .iter()
        .filter(|face| {
            face.neighbor.is_none() && face.centroid_m[1].abs() < 1e-12 && face.centroid_m[0] > 0.0
        })
        .map(|face| {
            (
                f.topology.cells[face.owner].centroid_m[0],
                velocity[face.owner][0],
            )
        })
        .collect::<Vec<_>>();
    floor.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut crossing = None;
    for pair in floor.windows(2) {
        let ((x0, u0), (x1, u1)) = (pair[0], pair[1]);
        if u0 < 0.0 && u1 >= 0.0 {
            crossing = Some(x0 + (x1 - x0) * (-u0) / (u1 - u0));
        }
    }
    crossing.expect("the floor flow reattaches")
}

#[test]
#[ignore = "turbulent backward-facing step validation; run by scripts/qualification/turbulence-validation.sh"]
fn backward_facing_step_reattaches_at_driver_seegmiller_length() {
    super::tests::log_steps();
    let (fixture, speed) = step();
    let result = super::tests::parallel(|| {
        CanonicalFluidProblem::prepare(fixture.input())
            .unwrap()
            .solve()
            .unwrap()
    });
    let x_r = reattachment(&fixture, result.velocity_m_per_s.canonical_values()) / H;
    let fields = result.turbulence.as_ref().unwrap();
    eprintln!(
        "backward-facing step Re_h {RE_H} ({:?} driver): x_r/h = {x_r:.3} (measured 6.26, {:+.1} %), U = {speed:.2} m/s, \
         y+ {:.2}..{:.2}, cells {}, outer {}",
        super::tests::driver(),
        100.0 * (x_r / 6.26 - 1.0),
        fields.wall_y_plus_range[0],
        fields.wall_y_plus_range[1],
        fixture.topology.cells.len(),
        result.outer_iterations
    );
    assert!((x_r / 6.26 - 1.0).abs() <= 0.10, "x_r/h = {x_r}");
}
