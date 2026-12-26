//! A radiating plate beside a moving coolant through the executed study: admission of the
//! compiled model, flow, temperatures, retained bytes and cold recovery.
use super::*;
use crate::physics::conjugate_heat::tests::{boundary, case, prescribe, Case};

const INLET: f64 = 600.0;

fn study(transient: bool) -> (FluidSteadyWorkload, SolverMeshArtifact) {
    let mut c: Case = case([3, 5, 2], ThermalInterfaceTransfer::Perfect);
    prescribe(&mut c, "channel_x_min", INLET);
    let velocity =
        || PrescribedValue::Constant([Velocity::new(1e-4), Velocity::new(0.0), Velocity::new(0.0)]);
    // Walls sliding with the flow keep it uniform, so the case needs no resolved profile.
    for name in [
        "interface_channel_plate",
        "channel_y_max",
        "channel_z_min",
        "channel_z_max",
    ] {
        let target = boundary(&c.mesh, name);
        c.model
            .constraints
            .push(AnalysisConstraint::Fluid(FluidConstraint {
                constraint_id: name.into(),
                kind: FluidConstraintKind::MovingWall {
                    target,
                    velocity: velocity(),
                },
            }));
    }
    let target = boundary(&c.mesh, "channel_x_min");
    c.model
        .constraints
        .push(AnalysisConstraint::Fluid(FluidConstraint {
            constraint_id: "inlet".into(),
            kind: FluidConstraintKind::PrescribedVelocity {
                target,
                value: velocity(),
            },
        }));
    // The wetted wall is one shared face under the names of both bodies.
    c.model.interfaces[0]
        .secondary
        .region_id
        .push_str("_channel_side");
    let target = boundary(&c.mesh, "plate_y_min");
    c.model.boundaries = vec![
        AnalysisBoundary {
            boundary_id: "outlet".into(),
            target: boundary(&c.mesh, "channel_x_max"),
            operator: BoundaryOperator::FluidOutletPressure {
                value: PrescribedValue::Constant(Pressure::new(0.0)),
            },
        },
        AnalysisBoundary {
            boundary_id: "surroundings".into(),
            target,
            operator: BoundaryOperator::ThermalRadiation {
                ambient_temperature: PrescribedValue::Constant(Temperature::new(290.0)),
                emissivity: SurfaceEmissivity::new(0.8),
            },
        },
    ];
    let step = &mut c.model.sequence.steps[0];
    if transient {
        step.procedure = AnalysisProcedure::TransientResponse;
        step.independent_domain = IndependentDomain::TimeSeconds {
            origin: 0.0,
            start: 0.0,
            end: 3000.0,
            interval_count: 3,
        };
        c.model.initial_conditions = vec![InitialCondition::Temperature(InitialConditionValue {
            initial_condition_id: "start".into(),
            target: InitialConditionTarget::WholeModel,
            frame: CoordinateFrame::Global,
            value: InitialValue::Uniform(Temperature::new(INLET)),
            applies_before_step_id: step.step_id.as_str().into(),
        })];
    }
    let step_id = step.step_id.clone();
    // A viscous coolant settles in few flow steps; its heat capacity stays that of water.
    c.model.cfd.as_mut().unwrap().dynamic_viscosity = DynamicViscosity::new(1.0);
    c.model.materials[1].fluid = Some(MaterialFluidModel::IncompressibleNewtonian {
        dynamic_viscosity: DynamicViscosity::new(1.0),
    });
    let (reference, _) = authored();
    let mut policy = reference.policy;
    policy.maximum_outer_iterations = 400;
    (
        FluidSteadyWorkload {
            model: c.model,
            step_id,
            policy,
            geometry_policy: FiniteVolumeProjectionPolicy::default(),
        },
        c.mesh,
    )
}

#[test]
fn a_radiating_conjugate_study_runs_steady_and_in_time_and_reopens() {
    for transient in [false, true] {
        let (workload, mesh) = study(transient);
        workload.validate().unwrap();
        let result = workload.execute(&mesh).unwrap();
        let energy = &result.conjugate_heat().unwrap().evidence.energy;
        assert!(energy.radiative_loss_w.unwrap() > 1.0, "{energy:?}");
        assert!(energy.relative_imbalance < 1e-6, "{energy:?}");
        let bytes = result.canonical_bytes().unwrap();
        let reopened = FluidSteadySolverResult::from_canonical_bytes_for(
            &bytes,
            Digest::sha256(&bytes),
            &workload,
            &mesh,
        )
        .unwrap();
        assert_eq!(reopened, result);
        reopened.recover_original(&workload, &mesh).unwrap();
    }
}

/// A generated signal has its values in the compiled model only, so the run asks again there.
#[test]
fn a_compiled_study_names_an_input_that_changes_over_time() {
    let wall = |values: [f64; 2]| {
        let (mut workload, _) = study(true);
        let signal_id = SignalId("wall".into());
        workload
            .model
            .signals
            .push(PhysicalSignal::Temperature(Signal {
                signal_id: signal_id.clone(),
                shape: SignalShape::Scalar,
                frame: None,
                representation: SignalRepresentation::Tabulated(TabulatedSignal {
                    domain: TabulatedSignalDomain::TimeSeconds,
                    knots: [0.0, 3000.0]
                        .into_iter()
                        .zip(values)
                        .map(|(at, value)| {
                            SignalKnot::continuous(
                                at,
                                SignalOrdinate::Real(SignalValue::Scalar(Temperature::new(value))),
                            )
                        })
                        .collect(),
                    interpolation: SignalInterpolation::Linear,
                    extrapolation: SignalExtrapolation::Reject,
                }),
                precision: SignalPrecision::Real64,
                evidence: SignalApproximationEvidence {
                    max_absolute_error: None,
                    max_relative_error: None,
                    derivative_max_absolute_error: None,
                    sample_count: 2,
                },
                provenance: SignalProvenance::Authored,
            }));
        let value = workload
            .model
            .constraints
            .iter_mut()
            .find_map(|constraint| match constraint {
                AnalysisConstraint::Thermal(ThermalConstraint {
                    kind: ThermalConstraintKind::Prescribed { value, .. },
                    ..
                }) => Some(value),
                _ => None,
            })
            .unwrap();
        *value = PrescribedValue::Signal(signal_id);
        workload
    };
    let error = wall([INLET, 700.0]).validate().unwrap_err().to_string();
    assert!(
        error.contains("changes over time, which a study of coolant flow and heat can't use yet. Use a constant value."),
        "{error}"
    );
    wall([INLET, INLET]).validate().unwrap();
}
