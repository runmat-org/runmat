use super::*;
use crate::fixtures::{fixture_model, FixtureId};
use crate::topology::test_meshes::entity;
use runmat_analysis_core::{
    AnalysisSequence, AssessmentEvidenceRequirement, AssessmentQuantity, AssessmentRule,
    AuthoredOutputExpression, AuthoredOutputPolicy, Position, ProcedureStep, PropertyRegionTarget,
};
use runmat_meshing_core::{MeshRegion, PersistentEntityKind};

/// Unit cube of copper (x < 0.5) and steel (x > 0.5) that share the mesh nodes at x = 0.5.
fn two_parts() -> (AnalysisModel, SolverMeshArtifact) {
    let mut mesh = runmat_meshing_core::fixtures::slab_mesh(2);
    let regions = ["copper", "steel"].map(|name| entity(PersistentEntityKind::Region, name));
    let mut elements = [Vec::new(), Vec::new()];
    let topology = &mut *mesh.topology;
    for element in &mut topology.volume_elements {
        let x = element.node_ids[..4]
            .iter()
            .map(|id| {
                topology.nodes[*id as usize - 1]
                    .coordinates_m
                    .canonical_value()[0]
            })
            .sum::<f64>()
            / 4.0;
        let side = usize::from(x > 0.5);
        element.region_id = regions[side].clone();
        elements[side].push(element.element_id);
    }
    mesh.topology.regions = regions
        .into_iter()
        .zip(elements)
        .map(|(region_id, element_ids)| MeshRegion {
            region_id,
            element_ids,
        })
        .collect();
    mesh.topology
        .regions
        .sort_by(|a, b| a.region_id.cmp(&b.region_id));
    mesh.seal_canonical_digest().unwrap();
    let mut model = fixture_model(FixtureId::CantileverLinearStatic);
    model.sequence =
        AnalysisSequence::from_steps("sequence", vec![ProcedureStep::structural_static("static")]);
    model.material_assignments = ["copper", "steel"]
        .map(|name| {
            let mut assignment = model.material_assignments[0].clone();
            assignment.target =
                PropertyRegionTarget::solid(runmat_meshing_core::fixtures::fixture_region(name));
            assignment
        })
        .to_vec();
    (model, mesh)
}

fn check(
    location: FieldLocation,
    quantity: ObservationQuantity,
    position: [f64; 3],
    limit: bool,
) -> Result<(), String> {
    let (mut model, mesh) = two_parts();
    if quantity == ObservationQuantity::Temperature {
        model.sequence =
            AnalysisSequence::from_steps("sequence", vec![ProcedureStep::thermal_steady("static")]);
    }
    let descriptor = quantity.quantity_descriptor().unwrap();
    let outputs = [AuthoredOutput {
        output_id: "sampled".into(),
        expression: AuthoredOutputExpression::Interpolation {
            source: Box::new(AuthoredOutputExpression::AnalysisField {
                step_id: "static".into(),
                quantity,
                location,
            }),
            positions: vec![Position::new(position)],
        },
        policy: AuthoredOutputPolicy::default(),
    }];
    let assessments = [AuthoredAssessment {
        assessment_id: "limit".into(),
        output_id: "sampled".into(),
        rule: AssessmentRule::Maximum {
            bound: AssessmentQuantity::try_from_descriptor(descriptor, 1.0).unwrap(),
        },
        evidence: AssessmentEvidenceRequirement::AuthoredSamples,
    }];
    let assessments = if limit { &assessments[..] } else { &[] };
    refuse_between_parts(assessments, &outputs, &model, &mesh).map_err(|error| error.to_string())
}

/// Each part has its own stress on the shared face, so a limit there names both parts and
/// stops; just inside a part, or without a limit, the output stays.
#[test]
fn a_limit_on_the_border_of_two_parts_names_them() {
    use ObservationQuantity::VonMisesStress;
    let border = [0.5, 0.3, 0.4];
    for (location, advice) in [
        (
            FieldLocation::Element,
            "move the point just inside the part",
        ),
        (
            FieldLocation::Node,
            "read the element stress (`field.element`)",
        ),
    ] {
        let message = check(location, VonMisesStress, border, true).unwrap_err();
        assert!(
            message.contains("`limit` judges `sampled`")
                && message.contains("`copper`")
                && message.contains("`steel`")
                && message.contains(advice),
            "{message}"
        );
        check(location, VonMisesStress, border, false).unwrap();
        check(location, VonMisesStress, [0.499, 0.3, 0.4], true).unwrap();
        check(location, VonMisesStress, [0.501, 0.3, 0.4], true).unwrap();
    }
}

/// Parts that share their nodes move together, so a displacement has one value on the border. So
/// has the temperature, which is one body's where a joint makes it jump.
#[test]
fn a_displacement_and_a_temperature_have_one_value_where_parts_share_nodes() {
    for border in [[0.5, 0.3, 0.4], [0.5, 0.5, 0.3], [0.5, 0.5, 0.5]] {
        for quantity in [
            ObservationQuantity::Displacement,
            ObservationQuantity::Temperature,
        ] {
            check(FieldLocation::Node, quantity, border, true).unwrap();
        }
    }
}
