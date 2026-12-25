//! What a study's limit on `magnitude(component(displacement, ...))` of a harmonic step reads: from
//! the authored output, through its lowered request and resolved plan, to the evaluated number.
use super::*;
use runmat_analysis_core::{
    lower_authored_observations, AuthoredExtremaTiePolicy, AuthoredFieldProjection, AuthoredOutput,
    AuthoredOutputExpression as Expression, AuthoredOutputPolicy, AuthoredRegionSource,
    AuthoredSpatialReduction, AuthoredVectorComponent as Axis,
};
use runmat_geometry_core::{GeometryRegionRef, GeometryRegionRole};

/// The first node's phasors along x, y and z, with amplitudes 5, 13 and 10. The nth node moves n
/// times as far.
const PHASORS: [f64; 6] = [3.0, 4.0, 5.0, 12.0, 8.0, -6.0];
const AXES: [(Axis, f64); 3] = [(Axis::X, 5.0), (Axis::Y, 13.0), (Axis::Z, 10.0)];

fn output(output_id: &str, expression: Expression) -> AuthoredOutput {
    AuthoredOutput {
        output_id: output_id.into(),
        expression,
        policy: AuthoredOutputPolicy::default(),
    }
}

fn projected(projection: AuthoredFieldProjection, source: Expression) -> Expression {
    Expression::Projection {
        projection,
        source: Box::new(source),
    }
}

fn displacement() -> Expression {
    Expression::AnalysisField {
        step_id: "harmonic".into(),
        quantity: ObservationQuantity::Displacement,
        location: FieldLocation::Node,
    }
}

fn magnitude(source: Expression) -> Expression {
    projected(AuthoredFieldProjection::Magnitude, source)
}

/// The number `reduction` of `read` gives over the whole part. `named` are the outputs `read` names.
fn evaluated(
    reduction: AuthoredSpatialReduction,
    read: Expression,
    named: Vec<AuthoredOutput>,
) -> f64 {
    let projection = projection(ElementOrder::Tet4);
    let part = projection.elements[0].region_id.analysis_selection_id();
    let limit = Expression::SpatialReduction {
        reduction,
        source: Box::new(read),
        target: AuthoredRegionSource::Geometry(GeometryRegionRef {
            module_path: "study".into(),
            geometry_id: "part".into(),
            region_id: part.unwrap(),
            role: GeometryRegionRole::Solid,
        }),
        ties: AuthoredExtremaTiePolicy::FirstCanonical,
    };
    let mut step = ProcedureStep::structural_harmonic("harmonic");
    step.independent_domain = runmat_analysis_core::IndependentDomain::FrequencyHertz(vec![60.0]);
    let outputs: Vec<_> = named.into_iter().chain([output("limit", limit)]).collect();
    let lowered = lower_authored_observations(&outputs, std::slice::from_ref(&step)).unwrap();
    step.observations = vec![lowered.last().unwrap().request.clone()];
    let definition = RecoveredFieldDefinition::new(
        "structural.displacement",
        ObservationQuantity::Displacement,
        FieldLocation::Node,
        RecoveredFieldEntityDomain::Nodes,
        ObservationValueShape::Vector3,
        RecoveredFieldNumericRepresentation::ComplexInterleaved,
    )
    .unwrap();
    let plan = resolve_observation_plan(
        &step,
        &projection,
        std::slice::from_ref(&definition),
        ObservationLimits::default(),
    )
    .unwrap();
    let values = (1..=4)
        .flat_map(|node| PHASORS.map(|part| part * f64::from(node)))
        .collect();
    let fields = catalog_at_sample(
        &projection,
        &definition,
        RecoveredFieldSample::FrequencyHertz(60.0),
        vec![4, 3, 2],
        values,
    );
    let results = evaluate_observations(&plan, &projection, &fields).unwrap();
    results[0].field.as_host_f64().unwrap()[0]
}

/// `reduction` of each axis's amplitude is `scale` times the first node's, with the component
/// written in place and as a named output.
fn reads_each_axis(reduction: AuthoredSpatialReduction, scale: f64) {
    let mut wrong = Vec::new();
    for (axis, amplitude) in AXES {
        let along = projected(AuthoredFieldProjection::Component(axis), displacement());
        let reference = Expression::OutputReference {
            output_id: "along".into(),
        };
        let nested = evaluated(reduction, magnitude(along.clone()), Vec::new());
        let named = evaluated(
            reduction,
            magnitude(reference),
            vec![output("along", along)],
        );
        for (form, value) in [("nested", nested), ("named", named)] {
            if (value - amplitude * scale).abs() > 1e-12 * amplitude * scale {
                wrong.push(format!(
                    "{axis:?} {form}: {value}, not {}",
                    amplitude * scale
                ));
            }
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}

#[test]
fn the_maximum_amplitude_along_an_axis_is_that_axis_s() {
    reads_each_axis(AuthoredSpatialReduction::Maximum, 4.0);
}

#[test]
fn the_minimum_amplitude_along_an_axis_is_that_axis_s() {
    reads_each_axis(AuthoredSpatialReduction::Minimum, 1.0);
}

#[test]
fn the_mean_amplitude_along_an_axis_is_that_axis_s() {
    reads_each_axis(AuthoredSpatialReduction::Mean, 2.5);
}

#[test]
fn the_magnitude_of_the_whole_complex_vector_covers_its_three_axes() {
    let whole = AXES.iter().map(|(_, a)| a * a).sum::<f64>().sqrt();
    for (reduction, scale) in [
        (AuthoredSpatialReduction::Maximum, 4.0),
        (AuthoredSpatialReduction::Minimum, 1.0),
        (AuthoredSpatialReduction::Mean, 2.5),
    ] {
        let value = evaluated(reduction, magnitude(displacement()), Vec::new());
        assert!(
            (value - whole * scale).abs() < 1e-12 * whole * scale,
            "{value}"
        );
    }
}
