//! The moment balance of beams held at more than one place.
use super::*;
use crate::diagnostics::FeaDiagnosticSeverity;
use runmat_analysis_core::{
    AnalysisConstraint, AnalysisModel, RegionTarget, StructuralConstraintKind,
    StructuralElementKind,
};

const MOMENT_NM: f64 = 125.0;

/// A beam from x = 0 through the loaded node at x = 1 m to x = 3 m, away from the global origin.
/// The first end is fixed.
fn beam_loaded_between_its_ends() -> AnalysisModel {
    let mut model = fixture_model(FixtureId::StructuralBeamCantileverEndMomentReference);
    let structural = model.structural.as_mut().unwrap();
    let mut end = structural.nodes[1].clone();
    end.node_id = 3;
    end.coordinates_m = runmat_types::physical::Quantity::new([3.0, 0.0, 0.0]);
    structural.nodes.push(end);
    for node in &mut structural.nodes {
        let [x, y, z] = node.coordinates_m.canonical_value();
        node.coordinates_m = runmat_types::physical::Quantity::new([x + 2.0, y - 5.0, z + 1.0]);
    }
    let mut second = structural.elements[0].clone();
    second.element_id = "beam_2".into();
    let StructuralElementKind::Beam(beam) = &mut second.kind else {
        panic!("the reference model holds a beam");
    };
    beam.node_ids = [2, 3];
    structural.elements.push(second);
    model
}

fn moment_balance(model: &AnalysisModel) -> (FeaDiagnosticSeverity, f64) {
    let result = crate::run_linear_static_with_options(
        model,
        ComputeBackend::Cpu,
        baseline_linear_static_options(),
    )
    .expect("the beam must solve");
    let balance = result
        .diagnostics
        .iter()
        .find(|diagnostic| diagnostic.code == "FEA_STRUCTURAL_MOMENT_BALANCE")
        .expect("a beam under a moment reports its moment balance");
    let requested = balance
        .message
        .split_whitespace()
        .find_map(|part| part.strip_prefix("structural_moment_requested_norm_n_m="))
        .unwrap()
        .parse()
        .unwrap();
    (balance.severity, requested)
}

#[test]
fn a_moment_between_two_fixed_ends_balances() {
    let mut model = beam_loaded_between_its_ends();
    let mut far_end = model.constraints[0].clone();
    let AnalysisConstraint::Structural(constraint) = &mut far_end else {
        panic!("the reference model fixes one end");
    };
    constraint.constraint_id = "fixed_far_end".into();
    constraint.kind = StructuralConstraintKind::Fixed {
        target: RegionTarget::point("node:3"),
    };
    model.constraints.push(far_end);
    // The two ends answer partly with moments and partly with a pair of forces.
    assert_eq!(
        moment_balance(&model),
        (FeaDiagnosticSeverity::Info, MOMENT_NM)
    );
}

#[test]
fn a_moment_on_a_beam_held_by_a_spring_balances() {
    let mut model = beam_loaded_between_its_ends();
    model.connectors = vec![runmat_analysis_core::AnalysisConnector {
        connector_id: "prop".into(),
        kind: runmat_analysis_core::ConnectorKind::IsotropicGroundSpring {
            target: RegionTarget::point("node:3"),
            stiffness: runmat_analysis_core::Stiffness::new(1.0e4),
        },
    }];
    assert_eq!(
        moment_balance(&model),
        (FeaDiagnosticSeverity::Info, MOMENT_NM)
    );
}
