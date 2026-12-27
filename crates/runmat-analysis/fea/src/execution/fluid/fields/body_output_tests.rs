//! Outputs over one body of a conjugate study read that body's elements.
use super::*;
use crate::{
    execution::fluid::workload::FluidCoupling,
    physics::conjugate_heat::{
        tests::{boundary, case, exact, input, prepare, prescribe, HEIGHT, PLATE, TOP},
        ConjugateHeatProblem,
    },
    results::{
        field::{RecoveredFieldCatalog, RecoveredFieldSample},
        observation::{evaluate_observations, resolve_observation_plan},
    },
};
use runmat_analysis_core::*;

fn reduced(id: &str, target: RegionTarget, spatial: SpatialReduction) -> ObservationRequest {
    let ObservationRequest::History(mut spec) = crate::tests::nodal_history_observation(
        id,
        ObservationQuantity::Temperature,
        SamplingPolicy::Final,
    ) else {
        unreachable!()
    };
    spec.target = ObservationTarget::Spatial(ExcitationTarget::Region(target));
    if spatial == SpatialReduction::Average {
        spec.output_location = FieldLocation::Global;
    }
    spec.reduction = Some(ReductionPolicy {
        spatial,
        series: SeriesReduction::None,
        extrema_ties: ExtremaTiePolicy::FirstCanonical,
    });
    ObservationRequest::Reduction(spec)
}

/// The body `selection` names, bound to its entities in the mesh as an admitted study's are.
pub(super) fn body(projection: &AnalysisProjection, selection: String) -> RegionTarget {
    let mut target = RegionTarget::volume(selection);
    target.cardinality = TargetCardinality::OneOrMore;
    let entities = projection
        .elements
        .iter()
        .flat_map(|element| std::iter::once(&element.region_id).chain(&element.provenance))
        .filter(|entity| target.matches_persistent_entity(entity))
        .cloned()
        .collect::<std::collections::BTreeSet<_>>();
    target
        .bind_resolved_entities(entities.into_iter().collect())
        .unwrap();
    target
}

#[test]
fn outputs_over_the_plate_match_series_conduction() {
    assert_plate_outputs(ThermalInterfaceTransfer::Perfect, 0.0);
    // 5000 W/m^2 through 2e-3 K m^2/W: the plate sits a further 10 K above the fluid.
    let resistance = 2e-3;
    assert_plate_outputs(
        ThermalInterfaceTransfer::Resistance(ThermalContactResistance::new(resistance)),
        resistance,
    );
}

fn assert_plate_outputs(transfer: ThermalInterfaceTransfer, resistance: f64) {
    let mut c = case([3, 10, 2], transfer);
    prescribe(&mut c, "channel_y_max", TOP);
    let p = prepare(&c);
    let flux = vec![0.0; p.topology.faces.len()];
    let energy = ConjugateHeatProblem::prepare(input(&c, &p, &flux))
        .unwrap()
        .solve()
        .unwrap();
    // The study publishes cell fields too, so its outputs resolve on the mesh with its faces.
    let definitions = field_definition_inventory(FluidCoupling::ConjugateHeat).unwrap();
    let nodal = definitions.last().unwrap().clone();
    let storage = AnalysisField::host_f64(
        nodal.field_id(),
        nodal.layout(),
        nodal.storage_shape(energy.temperature_k.len()).unwrap(),
        energy.temperature_k.clone(),
    );
    let field = RecoveredField::new(nodal, RecoveredFieldSample::Final, storage).unwrap();
    let plate = || {
        body(
            &p.projection,
            runmat_meshing_core::fixtures::fixture_solid("plate"),
        )
    };
    let mut step = ProcedureStep::coupled(
        "operating_point",
        CoupledPhysicsFamily::ConjugateHeatTransfer,
        AnalysisProcedure::Static,
    );
    step.observations = vec![
        reduced("coldest", plate(), SpatialReduction::Minimum),
        reduced("mean", plate(), SpatialReduction::Average),
        reduced("hottest", plate(), SpatialReduction::Maximum),
        reduced(
            "lid",
            boundary(&c.mesh, "channel_y_max"),
            SpatialReduction::Average,
        ),
    ];
    let plan =
        resolve_observation_plan(&step, &p.projection, &definitions, Default::default()).unwrap();
    let catalog = RecoveredFieldCatalog::new(&p.projection, vec![field]).unwrap();
    let results = evaluate_observations(&plan, &p.projection, &catalog).unwrap();
    for (result, y) in results
        .iter()
        .zip([PLATE - 1e-15, PLATE / 2.0, 0.0, HEIGHT])
    {
        let (value, expected) = (result.field.as_host_f64().unwrap()[0], exact(y, resistance));
        assert!(
            (value - expected).abs() < 1e-7 * expected,
            "{}: {value} K, exact {expected} K",
            result.observation_id.0
        );
    }
}

/// One value per element or node of two stacked bodies, 400 in `plate` and 300 in `channel`,
/// read back over each body beside the cell fields `coupling` publishes.
fn assert_each_body_reads_its_own_values(
    coupling: FluidCoupling,
    family: CoupledPhysicsFamily,
    field: RecoveredFieldDefinition,
) {
    let c = case([3, 10, 2], ThermalInterfaceTransfer::Perfect);
    let p = prepare(&c);
    let named = |selection| body(&p.projection, selection);
    let bodies = [
        (
            named(runmat_meshing_core::fixtures::fixture_solid("plate")),
            400.0,
        ),
        (
            named(runmat_meshing_core::fixtures::fixture_region("channel")),
            300.0,
        ),
    ];
    let of = |element: &crate::topology::ProjectedElement| {
        bodies
            .iter()
            .find(|(body, _)| {
                std::iter::once(&element.region_id)
                    .chain(&element.provenance)
                    .any(|entity| body.matches_persistent_entity(entity))
            })
            .unwrap()
            .1
    };
    let elements = p.projection.elements.iter().map(of).collect::<Vec<_>>();
    assert!(elements.windows(2).any(|pair| pair[0] != pair[1]));
    let components = field.value_shape().component_count().unwrap();
    let stored = |values: Vec<f64>| {
        let shape = field.storage_shape(values.len()).unwrap();
        let values = values
            .into_iter()
            .flat_map(|value| std::iter::repeat_n(value, components))
            .collect();
        let storage = AnalysisField::host_f64(field.field_id(), field.layout(), shape, values);
        RecoveredField::new(field.clone(), RecoveredFieldSample::Final, storage).unwrap()
    };
    let mut definitions = field_definition_inventory(coupling).unwrap();
    definitions.retain(|d| d.quantity() != field.quantity());
    definitions.push(field.clone());
    let request = |id: String, body: &RegionTarget, spatial: Option<SpatialReduction>| {
        let ObservationRequest::Reduction(mut spec) = reduced(
            &id,
            body.clone(),
            spatial.unwrap_or(SpatialReduction::Average),
        ) else {
            unreachable!()
        };
        spec.quantity = field.quantity();
        spec.value_shape = field.value_shape().clone();
        spec.source_location = field.location();
        if spec.output_location != FieldLocation::Global || spatial.is_none() {
            spec.output_location = field.location();
        }
        if spatial.is_none() {
            spec.reduction = None;
            return ObservationRequest::Field(spec);
        }
        // A study takes the smallest and largest value of one component.
        if components > 1 && spec.output_location != FieldLocation::Global {
            spec.component = ObservationComponent::X;
        }
        ObservationRequest::Reduction(spec)
    };
    let reductions = [
        None,
        Some(SpatialReduction::Minimum),
        Some(SpatialReduction::Average),
        Some(SpatialReduction::Maximum),
    ];
    let mut expected = Vec::new();
    let mut step = ProcedureStep::coupled("operating_point", family, AnalysisProcedure::Static);
    for (body, value) in &bodies {
        for (index, spatial) in reductions.iter().enumerate() {
            step.observations
                .push(request(format!("{value}_{index}"), body, *spatial));
            expected.push(*value);
        }
    }
    let plan =
        resolve_observation_plan(&step, &p.projection, &definitions, Default::default()).unwrap();
    let catalog = RecoveredFieldCatalog::new(&p.projection, vec![stored(elements)]).unwrap();
    let results = evaluate_observations(&plan, &p.projection, &catalog).unwrap();
    assert_eq!(results.len(), expected.len());
    for (result, expected) in results.iter().zip(expected) {
        let values = result.field.as_host_f64().unwrap();
        assert!(!values.is_empty());
        assert!(
            values.iter().all(|value| (value - expected).abs() < 1e-9),
            "{}: {:?}, exact {expected}",
            result.observation_id.0,
            &values[..values.len().min(8)]
        );
    }
}

#[test]
fn an_element_field_over_a_body_beside_a_fluid_reads_that_body() {
    let stress = RecoveredFieldDefinition::new(
        "solid.von_mises",
        ObservationQuantity::VonMisesStress,
        FieldLocation::Element,
        RecoveredFieldEntityDomain::VolumeElements,
        ObservationQuantity::VonMisesStress.canonical_value_shape(),
        RecoveredFieldNumericRepresentation::Real,
    )
    .unwrap();
    assert_each_body_reads_its_own_values(
        FluidCoupling::FluidStructure,
        CoupledPhysicsFamily::FluidStructureInteraction,
        stress,
    );
}

#[test]
fn cell_fields_of_a_flow_with_two_fluid_bodies_read_each_body() {
    for quantity in [
        ObservationQuantity::FluidPressure,
        ObservationQuantity::FluidVelocity,
    ] {
        let definition = field_definition_inventory(FluidCoupling::Standalone)
            .unwrap()
            .into_iter()
            .find(|definition| {
                definition.quantity() == quantity && definition.location() == FieldLocation::Cell
            })
            .unwrap();
        assert_each_body_reads_its_own_values(
            FluidCoupling::Standalone,
            CoupledPhysicsFamily::ConjugateHeatTransfer,
            definition,
        );
    }
}
