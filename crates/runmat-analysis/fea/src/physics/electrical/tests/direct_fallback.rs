//! An electrical run whose linear solves fall back to the factorization keeps its potentials and
//! records the fallback.
use super::*;
use crate::{
    contracts::{DirectSolveFallback, IterativeSolveStall, SolverMethod, SolverPreconditioner},
    solve::shared_sparse::stall::ForcedStagnation,
};

fn face(name: &str) -> RegionTarget {
    RegionTarget::boundary(runmat_meshing_core::fixtures::fixture_face(name))
}

/// The slab at 0 V on its left face and, on its right face, 2 V, a 2.5 A current terminal or the
/// potential of the left face.
fn cases() -> [(&'static str, AnalysisModel); 3] {
    let left = |equation| {
        let mut model = model(equation);
        prescribe(&mut model, "left".into(), face("slab_left"), 0.0);
        model
    };
    let electrical = |id: &str, kind| {
        AnalysisConstraint::Electrical(ElectricalConstraint {
            constraint_id: id.into(),
            kind,
        })
    };
    let mut voltage = left(StaticElectricalEquation::Electrostatics);
    prescribe(&mut voltage, "right".into(), face("slab_right"), 2.0);
    let mut current = left(StaticElectricalEquation::SteadyConduction);
    current.constraints.push(electrical(
        "right",
        ElectricalConstraintKind::IntegralCurrent {
            target: face("slab_right"),
            value: PrescribedValue::Constant(ElectricCurrent::new(2.5)),
        },
    ));
    let mut periodic = charge_density::charged_model(1e-6, 0.0);
    periodic
        .constraints
        .retain(|constraint| constraint.constraint_id() != "right");
    periodic.constraints.push(electrical(
        "periodic",
        ElectricalConstraintKind::Periodic(PeriodicConstraint {
            pair: PairedConstraint {
                primary: face("slab_left"),
                secondary: face("slab_right"),
                pairing: PairingPolicy::GeometricTolerance(Length::new(1e-9)),
            },
            transform: PeriodicTransform::Translation(Translation::new([1.0, 0.0, 0.0])),
        }),
    ));
    [
        ("voltage", voltage),
        ("current terminal", current),
        ("periodic", periodic),
    ]
}

#[test]
fn a_stalled_electrical_solve_records_its_direct_fallback() {
    let mesh = mesh(ElementOrder::Tet10, 2);
    for (name, model) in cases() {
        let direct = solve(&model, &mesh);
        assert!(direct.direct_fallbacks.is_empty(), "{name}");
        let stalled = {
            let _forced = ForcedStagnation::set(true);
            solve(&model, &mesh)
        };
        assert_eq!(
            stalled.direct_fallbacks,
            [DirectSolveFallback {
                abandoned_method: SolverMethod::AssembledPcg,
                abandoned_preconditioner: SolverPreconditioner::Amg,
                stall: IterativeSolveStall::Stagnated,
            }],
            "{name}"
        );
        assert_eq!(
            (stalled.solver_method, stalled.preconditioner),
            (
                SolverMethod::SparseDirectCholesky,
                SolverPreconditioner::None
            ),
            "{name}"
        );
        for (a, b) in stalled
            .potential_v
            .canonical_values()
            .iter()
            .zip(direct.potential_v.canonical_values())
        {
            assert_relative(1.0 + a, 1.0 + b, 1e-9);
        }
    }
}
