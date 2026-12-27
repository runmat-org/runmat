//! `pressure_drop` through the shared paired-port observation on fully developed flows: the drop
//! between the inlet and outlet faces is (−dp/dx)·L, with −dp/dx = 12 µ Ū / h² between plates
//! and 8 µ Ū / R² in a round pipe (Hagen–Poiseuille).
use super::*;
use crate::results::{
    field::RecoveredFieldCatalog,
    observation::{
        evaluate_observations, resolve_observation_plan, ObservationLimits, ObservationResult,
    },
};
use runmat_meshing_core::{PersistentEntityId, PersistentEntityKind};

fn port(name: &str) -> PersistentEntityId {
    PersistentEntityId::new(
        PersistentEntityKind::Face,
        name.to_string(),
        vec!["root".into()],
    )
}

type Ported = (FluidSteadyWorkload, SolverMeshArtifact, f64, f64);

/// The role of a boundary face, from its centroid.
enum Role {
    /// Prescribed velocity, the inlet port.
    Inlet([f64; 3]),
    /// 0 Pa, the outlet port.
    Outlet,
    Wall,
    Symmetry,
}

/// Binds every boundary face of `mesh` by `role` and requests the inlet-to-outlet
/// `pressure_drop`. Returns the workload, the sealed mesh, the discrete mean inlet speed and
/// the inlet area.
fn ported(mut mesh: SolverMeshArtifact, role: impl Fn([f64; 3]) -> Role) -> Ported {
    let coordinates = |id: u64, mesh: &SolverMeshArtifact| {
        mesh.topology.nodes[id as usize - 1]
            .coordinates_m
            .canonical_value()
    };
    let mut faces = Vec::new();
    for face in &mesh.topology.boundary_faces {
        let corners = face.node_ids[..3]
            .iter()
            .map(|id| coordinates(*id, &mesh))
            .collect::<Vec<_>>();
        let centroid: [f64; 3] =
            std::array::from_fn(|k| corners.iter().map(|x| x[k]).sum::<f64>() / 3.0);
        let edge = |a: usize, b: usize| -> [f64; 3] {
            std::array::from_fn(|k| corners[b][k] - corners[a][k])
        };
        let (u, v) = (edge(0, 1), edge(0, 2));
        let cross = [
            u[1] * v[2] - u[2] * v[1],
            u[2] * v[0] - u[0] * v[2],
            u[0] * v[1] - u[1] * v[0],
        ];
        let area = 0.5 * cross.iter().map(|x| x * x).sum::<f64>().sqrt();
        faces.push((face.face_id, centroid, area));
    }
    let mut constraints = Vec::new();
    let mut boundaries = Vec::new();
    let (mut flow, mut inlet_area) = (0.0, 0.0);
    for (face, (face_id, centroid, area)) in mesh.topology.boundary_faces.iter_mut().zip(&faces) {
        let own = port(&format!("face-{face_id}"));
        let mut target = RegionTarget::boundary(format!("face-{face_id}"));
        target.bind_resolved_entities(vec![own.clone()]).unwrap();
        face.provenance = vec![own];
        match role(*centroid) {
            Role::Inlet(velocity) => {
                face.provenance.push(port("inlet"));
                flow += velocity[0] * area;
                inlet_area += area;
                constraints.push(AnalysisConstraint::Fluid(FluidConstraint {
                    constraint_id: format!("inlet-{face_id}"),
                    kind: FluidConstraintKind::PrescribedVelocity {
                        target,
                        value: PrescribedValue::Constant(velocity.map(Velocity::new)),
                    },
                }));
            }
            Role::Outlet => {
                face.provenance.push(port("outlet"));
                boundaries.push(AnalysisBoundary {
                    boundary_id: format!("outlet-{face_id}"),
                    target,
                    operator: BoundaryOperator::FluidOutletPressure {
                        value: PrescribedValue::Constant(Pressure::new(0.0)),
                    },
                });
            }
            Role::Wall => constraints.push(AnalysisConstraint::Fluid(FluidConstraint {
                constraint_id: format!("wall-{face_id}"),
                kind: FluidConstraintKind::NoSlipWall { target },
            })),
            Role::Symmetry => constraints.push(AnalysisConstraint::Fluid(FluidConstraint {
                constraint_id: format!("span-{face_id}"),
                kind: FluidConstraintKind::Symmetry { target },
            })),
        }
    }
    mesh.seal_canonical_digest().unwrap();
    let (mut workload, _) = authored();
    workload.model.constraints = constraints;
    workload.model.boundaries = boundaries;
    workload.policy = crate::physics::cfd::canonical::CanonicalFluidPolicy::default();
    workload.geometry_policy = crate::topology::FiniteVolumeProjectionPolicy::default();
    let mut drop = RegionTarget::boundary("inlet".to_string());
    drop.bind_resolved_entities(vec![port("inlet")]).unwrap();
    let mut outlet = RegionTarget::boundary("outlet".to_string());
    outlet.bind_resolved_entities(vec![port("outlet")]).unwrap();
    workload.model.sequence.steps[0]
        .observations
        .push(ObservationRequest::Reduction(ObservationSpec {
            observation_id: ObservationId("pressure_drop".into()),
            quantity: ObservationQuantity::FluidPressure,
            value_shape: ObservationValueShape::Scalar,
            target: ObservationTarget::RegionPair {
                first: drop,
                second: outlet,
            },
            source_location: FieldLocation::Face,
            output_location: FieldLocation::Global,
            recovery: RecoveryPolicy::Native,
            component: ObservationComponent::All,
            frame: CoordinateFrame::Global,
            sign_convention: SignConvention::Native,
            complex_representation: ComplexRepresentation::Real,
            sampling: SamplingPolicy::Final,
            reduction: Some(ReductionPolicy {
                spatial: SpatialReduction::MeanDifference,
                series: SeriesReduction::None,
                extrema_ties: ExtremaTiePolicy::FirstCanonical,
            }),
            storage: ObservationStoragePolicy {
                precision: SignalPrecision::Real64,
                compression: CompressionPolicy::Lossless,
                retention: RetentionPolicy::Canonical,
                partial_access: PartialAccessPolicy::ManifestAndChunks,
            },
            purpose: ObservationPurpose::Publication,
            cost: ObservationCostPolicy::UpperBound(ObservationCostEstimate {
                operation_count: 100_000_000,
                peak_resident_bytes: 1_000_000_000,
                stored_bytes: 1_000_000,
                transfer_bytes: 1_000_000,
                collective_count: 0,
            }),
        }));
    (workload, mesh, flow / inlet_area, inlet_area)
}

/// Unit channel, walls at y = 0 and 1, symmetry planes at z = 0 and 1 (plane flow), the
/// parabolic profile u = 6 Ū y (1 − y) with Ū = 1 m/s prescribed face by face at x = 0 and
/// 0 Pa at x = 1. µ = 1 Pa·s and ρ = 1 kg/m³ (Re = 1).
fn channel(n: usize) -> Ported {
    ported(fixtures::slab_mesh(n), |[x, y, z]| {
        if x.abs() < 1e-12 {
            Role::Inlet([6.0 * y * (1.0 - y), 0.0, 0.0])
        } else if (x - 1.0).abs() < 1e-12 {
            Role::Outlet
        } else if y.abs() < 1e-12 || (y - 1.0).abs() < 1e-12 {
            Role::Wall
        } else {
            assert!(z.abs() < 1e-12 || (z - 1.0).abs() < 1e-12);
            Role::Symmetry
        }
    })
}

/// Pipe length over radius.
const PIPE_LENGTH: f64 = 3.0;

/// A straight tetrahedral pipe of radius 1 m and length [`PIPE_LENGTH`] along x: the cube
/// fixture with its square cross-section mapped onto the unit disk. A point at square radius
/// s = max(|a|, |b|) and Euclidean radius ρ moves along its ray to radius ρ (1 − s²) + s³,
/// which leaves the centre unchanged and puts the square's boundary on the circle. The radius grows monotonically along each ray (dr/ds ≥ 3 − 2√2), so every tetrahedron
/// keeps its orientation. The inlet carries the Poiseuille profile u = 2 Ū (1 − r²) with
/// Ū = 1 m/s, the side is a no-slip wall and the outlet is at 0 Pa. µ = ρ = 1 (Re = 2).
/// The discrete wall is the inscribed polygon, so the radius converges at second order.
fn pipe(lateral: usize, axial: usize) -> Ported {
    let mut mesh = fixtures::slab_bar_mesh(axial, lateral);
    for node in &mut mesh.topology.nodes {
        let [x, y, z] = node.coordinates_m.canonical_value();
        let (a, b) = (2.0 * y - 1.0, 2.0 * z - 1.0);
        let (s, rho) = (a.abs().max(b.abs()), a.hypot(b));
        let scale = if rho == 0.0 {
            1.0
        } else {
            (rho * (1.0 - s * s) + s * s * s) / rho
        };
        node.coordinates_m =
            runmat_types::physical::Quantity::new([PIPE_LENGTH * x, a * scale, b * scale]);
    }
    ported(mesh, |[x, y, z]| {
        if x.abs() < 1e-12 {
            Role::Inlet([2.0 * (1.0 - (y * y + z * z)).max(0.0), 0.0, 0.0])
        } else if (x - PIPE_LENGTH).abs() < 1e-12 {
            Role::Outlet
        } else {
            Role::Wall
        }
    })
}

/// The observed drop, the discrete mean inlet speed and the inlet area.
fn pressure_drop((workload, mesh, mean_speed, area): Ported) -> (f64, f64, f64) {
    let observed = observed(&workload, &mesh);
    let drop = observed[0].field.as_host_f64().unwrap()[0];
    assert_eq!(observed[0].quantity, ObservationQuantity::FluidPressure);
    (drop, mean_speed, area)
}

/// Solves the flow and evaluates the outputs of its step.
fn observed(workload: &FluidSteadyWorkload, mesh: &SolverMeshArtifact) -> Vec<ObservationResult> {
    let result = workload.execute(mesh).unwrap();
    let source = workload.prepare(mesh).unwrap();
    let request = result.native_field_request(workload, mesh).unwrap();
    let artifact = result
        .recover_native_fields(workload, mesh, &request)
        .unwrap();
    let definitions = artifact
        .fields()
        .iter()
        .map(|field| field.definition().clone())
        .collect::<Vec<_>>();
    let catalog = RecoveredFieldCatalog::new_for_topology(
        source.source.projection_digest,
        artifact.entity_counts(),
        artifact.into_fields(),
    )
    .unwrap();
    let plan = resolve_observation_plan(
        &workload.model.sequence.steps[0],
        &source.source,
        &definitions,
        ObservationLimits::default(),
    )
    .unwrap();
    evaluate_observations(&plan, &source.source, &catalog).unwrap()
}

// witness: FEA-FLUID-OUTPUTS-001/pressure_drop_and_flow_rate @ incompressible_laminar_steady/tet4/numerical_kernel;
//   coverage: partial; check: plane-poiseuille; boundary: the face-pressure mean difference between the inlet and outlet
//   of plane Poiseuille flow approaches (−dp/dx)·L = 12 µ Ū L / h² under refinement; developing
//   and three-dimensional flows are not referenced.
#[test]
fn pressure_drop_of_plane_poiseuille_flow_is_twelve_mu_u_l_over_h_squared() {
    let mut errors = Vec::new();
    for n in [3, 6] {
        let (drop, mean_speed, _) = pressure_drop(channel(n));
        // Reference from the discrete inlet flow: −dp/dx = 12 µ Ū / h², L = h = 1.
        let reference = 12.0 * mean_speed;
        let error = (drop - reference).abs() / reference;
        eprintln!("pressure_drop n={n}: {drop:.5} Pa, reference {reference:.5} Pa, relative error {error:.3e}");
        errors.push(error);
    }
    assert!(errors[1] < errors[0], "no refinement gain: {errors:?}");
    assert!(errors[1] < 0.05, "relative error {:?}", errors[1]);
}

// witness: FEA-FLUID-OUTPUTS-001/pressure_drop_and_flow_rate @ incompressible_laminar_steady/tet4/numerical_kernel;
//   coverage: partial; check: hagen-poiseuille; boundary: the face-pressure mean difference between the inlet and outlet
//   of a tetrahedral round pipe with a Poiseuille inlet approaches 8 µ Ū L / R² under refinement;
//   the developing-flow entrance loss is not referenced here.
#[test]
fn pressure_drop_of_a_tetrahedral_pipe_is_hagen_poiseuille() {
    let mut errors = Vec::new();
    for (lateral, axial) in [(4, 6), (8, 12)] {
        let (drop, mean_speed, area) = pressure_drop(pipe(lateral, axial));
        // Reference from the discrete inlet: the polygon's equal-area radius, R² = A / π.
        let reference = 8.0 * mean_speed * PIPE_LENGTH * std::f64::consts::PI / area;
        let error = (drop - reference).abs() / reference;
        eprintln!(
            "pipe pressure_drop {lateral}x{axial}: {drop:.5} Pa, reference {reference:.5} Pa, relative error {error:.3e}"
        );
        errors.push(error);
    }
    assert!(errors[1] < errors[0], "no refinement gain: {errors:?}");
    assert!(errors[1] < 0.05, "relative error {:?}", errors[1]);
}

/// Outputs of the plane channel over its whole body, the unit cube, declared as cells. With the
/// parabola u = 6 Ū y (1 − y) and a pressure that falls linearly to 0 at the outlet: the mean speed
/// is 2/3 of the peak 1.5 Ū, the rms speed is √(6/5) Ū, the integral of the speed is Ū, and the
/// mean pressure is half the drop, 6 µ Ū.
#[test]
fn cell_fields_of_plane_poiseuille_flow_are_reduced_over_the_body() {
    let mut errors: Vec<[f64; 4]> = Vec::new();
    for n in [4, 8] {
        let (mut workload, mesh, mean_speed, _) = channel(n);
        let source = workload.prepare(&mesh).unwrap();
        let projection = &source.source;
        let entities = projection
            .elements
            .iter()
            .map(|element| element.region_id.clone())
            .collect::<std::collections::BTreeSet<_>>();
        let mut body = RegionTarget::volume("channel");
        body.bind_resolved_entities(entities.into_iter().collect())
            .unwrap();
        let mut cells = body.clone();
        cells.expected_topology = ExpectedTopology::Cell;
        let observations = &mut workload.model.sequence.steps[0].observations;
        let Some(ObservationRequest::Reduction(template)) = observations.pop() else {
            unreachable!()
        };
        for (target, quantity, spatial) in [
            (
                &cells,
                ObservationQuantity::FluidVelocity,
                SpatialReduction::Average,
            ),
            (
                &cells,
                ObservationQuantity::FluidVelocity,
                SpatialReduction::RootMeanSquare,
            ),
            (
                &body,
                ObservationQuantity::FluidVelocity,
                SpatialReduction::Integral,
            ),
            (
                &cells,
                ObservationQuantity::FluidPressure,
                SpatialReduction::Average,
            ),
        ] {
            let mut spec = template.clone();
            spec.observation_id = ObservationId(format!("output_{}", observations.len()));
            spec.quantity = quantity;
            if quantity == ObservationQuantity::FluidVelocity {
                spec.value_shape = ObservationValueShape::Vector3;
                spec.component = ObservationComponent::X;
            }
            spec.target = ObservationTarget::Spatial(ExcitationTarget::Region(target.clone()));
            spec.source_location = FieldLocation::Cell;
            spec.reduction.as_mut().unwrap().spatial = spatial;
            observations.push(ObservationRequest::Reduction(spec));
        }
        let values = observed(&workload, &mesh)
            .iter()
            .map(|result| result.field.as_host_f64().unwrap()[0])
            .collect::<Vec<_>>();
        let references = [1.0, 1.2_f64.sqrt(), 1.0, 6.0].map(|value| value * mean_speed);
        errors.push(std::array::from_fn(|k| {
            (values[k] - references[k]).abs() / references[k]
        }));
        eprintln!("n={n}: {values:?}, by hand {references:?}");
    }
    for k in 0..4 {
        assert!(errors[1][k] < 0.05, "output {k}: {errors:?}");
        assert!(
            errors[1][k] <= errors[0][k].max(1e-9),
            "output {k}: {errors:?}"
        );
    }
}
