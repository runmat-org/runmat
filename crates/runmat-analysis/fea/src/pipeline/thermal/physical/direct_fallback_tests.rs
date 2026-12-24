//! A thermal run whose linear solves fall back to the factorization keeps its result.
use runmat_analysis_core::*;

use crate::{
    diagnostics::FeaDiagnostic,
    execution::ThermalWorkload,
    physics::thermal::qualification::{left_temperature, mesh, workload},
    solve::shared_sparse::stall::{ForcedStagnation, DIRECT_FALLBACK_CODE},
    ThermalProcedureControl,
};

fn hot_left() -> ThermalWorkload {
    let mut input = workload();
    left_temperature(
        &mut input,
        PrescribedValue::Constant(Temperature::new(400.0)),
    );
    input
}

/// The hot-left slab with a convective right face in place of the radiating one.
fn linear() -> ThermalWorkload {
    let mut input = hot_left();
    input
        .model
        .boundaries
        .retain(|boundary| boundary.boundary_id != "gray-radiation");
    input.model.boundaries.push(AnalysisBoundary {
        boundary_id: "right-film".into(),
        target: RegionTarget::boundary(runmat_meshing_core::fixtures::fixture_face("slab_right")),
        operator: BoundaryOperator::ThermalConvection {
            ambient_temperature: PrescribedValue::Constant(Temperature::new(300.0)),
            coefficient: HeatTransferCoefficient::new(25.0),
        },
    });
    input
}

/// The convective cell whose right face follows its left face, solved in the reduced system.
fn related() -> ThermalWorkload {
    let mut input = linear();
    input.model.constraints = vec![AnalysisConstraint::Thermal(ThermalConstraint {
        constraint_id: "left-right".into(),
        kind: ThermalConstraintKind::Periodic(PeriodicConstraint {
            pair: PairedConstraint {
                primary: RegionTarget::boundary(runmat_meshing_core::fixtures::fixture_face(
                    "slab_left",
                )),
                secondary: RegionTarget::boundary(runmat_meshing_core::fixtures::fixture_face(
                    "slab_right",
                )),
                pairing: PairingPolicy::GeometricTolerance(Length::new(1e-9)),
            },
            transform: PeriodicTransform::Translation(Translation::new([1.0, 0.0, 0.0])),
        }),
    })];
    input
}

fn transient(mut input: ThermalWorkload, interval_count: usize) -> ThermalWorkload {
    let mut step = ProcedureStep::thermal_transient("heat");
    step.independent_domain = IndependentDomain::TimeSeconds {
        origin: 0.0,
        start: 0.0,
        end: 1.0,
        interval_count,
    };
    input.model.sequence = AnalysisSequence::from_steps("fallback", vec![step]);
    input.procedure = ThermalProcedureControl::BackwardEuler { snapshot_count: 4 };
    input
}

#[test]
fn a_thermal_solve_that_falls_back_is_accepted_with_its_warning() {
    let mesh = mesh(false);
    let fallbacks = |result: &crate::contracts::FeaThermalRunResult| {
        let warning = |diagnostic: &&FeaDiagnostic| diagnostic.code == DIRECT_FALLBACK_CODE;
        result.run.diagnostics.iter().filter(warning).count()
    };
    for (name, input) in [
        ("steady", linear()),
        ("steady relations", related()),
        ("steady radiation", hot_left()),
        ("transient", transient(linear(), 3)),
        ("transient relations", transient(related(), 3)),
        ("many steps", transient(linear(), 300)),
        ("transient radiation", transient(hot_left(), 3)),
        ("many radiation steps", transient(hot_left(), 300)),
    ] {
        let direct = input.execute(&mesh).unwrap();
        assert_eq!(fallbacks(&direct), 0, "{name}");
        let stalled = {
            let _forced = ForcedStagnation::set(true);
            input
                .execute(&mesh)
                .unwrap_or_else(|error| panic!("{name}: {error:?}"))
        };
        assert!(fallbacks(&stalled) > 0, "{name}");
        crate::execution::ThermalSolverResultManifest::from_result(&stalled).unwrap();
    }
}
