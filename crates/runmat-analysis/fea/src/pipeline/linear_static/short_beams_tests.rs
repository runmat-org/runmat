use runmat_analysis_core::{AnalysisModel, StructuralElementKind};
use runmat_types::physical::{kind, Quantity};

use super::stopped_by_rounding;
use crate::{
    assembly::{assemble_structural_system, AssemblySummary, StructuralFormulationRequirement},
    contracts::{FeaRunError, LinearStaticSolveOptions},
    excitation::{realize_step_excitations, ExcitationSamplePoint},
    fixtures::{
        fixture_model, replace_fixture_excitations, FixtureExcitation, FixtureExcitationKind,
        FixtureId,
    },
    pipeline::linear_static::solve::solve_static_system,
    solve::linear::LinearSolveResult,
};

/// A cantilever of 3 m in `count` equal beam elements with 10 N across its free end, which moves
/// it by 7 cm.
fn cantilever(count: usize) -> AnalysisModel {
    let mut model = fixture_model(FixtureId::StructuralBeamCantileverEndMomentReference);
    let structural = model.structural.as_mut().unwrap();
    let node = structural.nodes[0].clone();
    let element = structural.elements[0].clone();
    structural.nodes = (0..=count)
        .map(|index| {
            let mut node = node.clone();
            node.node_id = index as u32 + 1;
            node.coordinates_m =
                Quantity::<kind::Position, _>::new([3.0 * index as f64 / count as f64, 0.0, 0.0]);
            node
        })
        .collect();
    structural.elements = (0..count)
        .map(|index| {
            let mut element = element.clone();
            element.element_id = format!("beam_{}", index + 1);
            if let StructuralElementKind::Beam(beam) = &mut element.kind {
                beam.node_ids = [index as u32 + 1, index as u32 + 2];
            }
            element
        })
        .collect();
    replace_fixture_excitations(
        &mut model,
        vec![FixtureExcitation {
            id: "tip_force_y".into(),
            region_id: format!("node:{}", count + 1),
            kind: FixtureExcitationKind::Force([0.0, 10.0, 0.0]),
        }],
    );
    model
}

fn solve(model: &AnalysisModel) -> (AssemblySummary, Result<LinearSolveResult, FeaRunError>) {
    let excitations = realize_step_excitations(
        model,
        &model.sequence.steps[0],
        ExcitationSamplePoint::Static,
    )
    .unwrap();
    let summary = assemble_structural_system(
        model,
        &excitations,
        None,
        StructuralFormulationRequirement::PhysicalDiscretization,
    )
    .unwrap();
    let result = solve_static_system(
        &summary,
        &LinearStaticSolveOptions::default(),
        None,
        None,
        None,
    );
    (summary, result)
}

#[test]
fn a_frame_with_too_short_elements_is_told_to_use_longer_ones() {
    let (_, result) = solve(&cantilever(300));
    let message = result
        .expect_err("300 elements leave more than 1e-8")
        .to_string();
    assert!(message.contains("FEA_BEAM_ELEMENTS_TOO_SHORT"), "{message}");
    assert!(message.contains("300 beam elements"), "{message}");
    assert!(message.contains("from 10.000 mm"), "{message}");
    // The advice works: the same frame with longer elements solves.
    solve(&cantilever(30)).1.unwrap();
}

#[test]
fn a_wrong_solution_or_a_loose_frame_is_not_blamed_on_short_elements() {
    let (summary, result) = solve(&cantilever(30));
    let mut result = result.unwrap();
    result.converged = false;
    result.relative_residual = Some(1.0e-6);
    result.residual_norm = 1.0e-3;
    // 1e-3 N is far above what rounding leaves with 30 elements.
    assert_eq!(stopped_by_rounding(&summary, &result), None);

    // Within rounding, but moving a thousand times further than its members can bend.
    let (summary, _) = solve(&cantilever(300));
    let mut loose = result.clone();
    loose.solution = vec![0.0; summary.dof_count];
    for value in loose.solution.iter_mut().skip(6) {
        *value = 1.0e3;
    }
    assert_eq!(stopped_by_rounding(&summary, &loose), None);
}
