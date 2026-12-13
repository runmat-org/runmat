//! `fea.results_extrema`: the smallest and largest stored value of one result field, read from
//! every node, element or integration-point value set, optionally restricted to one named
//! region of the run's solver mesh.
use super::super::*;
use super::point_field::{
    reduction, PointError, PointMesh, SelectedField, ANALYSIS_RESULTS_EXTREMA_OPERATION,
    ANALYSIS_RESULTS_EXTREMA_OP_VERSION, EXTREMA,
};

#[cfg(test)]
#[path = "extrema/tests.rs"]
mod tests;

/// Extrema of a saved run's field (its stored field pages).
pub fn analysis_results_extrema_by_run_id_op(
    request: AnalysisResultsExtremaRequest,
    context: OperationContext,
) -> Result<OperationEnvelope<AnalysisResultsExtremaData>, OperationErrorEnvelope> {
    let run_id = request.run_id.clone();
    super::point_field::with_saved_results(EXTREMA, &context, &run_id, || {
        SelectedField::saved(&request.run_id, &request.field_id, request.mode)
            .and_then(|field| extrema(&field, &request))
            .map(|data| envelope(&context, data))
            .map_err(|error| error.envelope(EXTREMA, &context))
    })
}

/// Extrema of a field of a run held by the current session (its in-memory fields).
pub fn analysis_results_extrema_op(
    run_result: &AnalysisRunResult,
    request: AnalysisResultsExtremaRequest,
    context: OperationContext,
) -> Result<OperationEnvelope<AnalysisResultsExtremaData>, OperationErrorEnvelope> {
    SelectedField::session(run_result, &request.field_id, request.mode)
        .and_then(|field| extrema(&field, &request))
        .map(|data| envelope(&context, data))
        .map_err(|error| error.envelope(EXTREMA, &context))
}

fn envelope(
    context: &OperationContext,
    data: AnalysisResultsExtremaData,
) -> OperationEnvelope<AnalysisResultsExtremaData> {
    OperationEnvelope::new(
        ANALYSIS_RESULTS_EXTREMA_OPERATION,
        ANALYSIS_RESULTS_EXTREMA_OP_VERSION,
        context,
        data,
    )
}

fn extrema(
    field: &SelectedField,
    request: &AnalysisResultsExtremaRequest,
) -> Result<AnalysisResultsExtremaData, PointError> {
    let reduction = reduction(field, request.component, false)?;
    let mesh = PointMesh::load(request.solver_mesh_artifact_path.as_deref())?;
    let per_entity = mesh.values_per_entity(field)?;
    let nodal = field.location == AnalysisFieldLocation::Node;
    let kept = request
        .region
        .as_deref()
        .map(|region| region_entities(&mesh, region, nodal))
        .transpose()?;
    let mut count = 0usize;
    let mut minimum: Option<(f64, usize)> = None;
    let mut maximum: Option<(f64, usize)> = None;
    field.scan(|entity, set| {
        if kept.as_ref().is_some_and(|kept| !kept[entity / per_entity]) {
            return Ok(());
        }
        let value = field.scalar(set, reduction);
        if !value.is_finite() {
            return Err(PointError::input(
                "FIELD_NOT_FINITE",
                format!(
                    "field '{}' has a non-finite value at entity {entity}",
                    field.field_id
                ),
            )
            .with("entity", entity));
        }
        count += 1;
        if minimum.is_none_or(|(best, _)| value < best) {
            minimum = Some((value, entity));
        }
        if maximum.is_none_or(|(best, _)| value > best) {
            maximum = Some((value, entity));
        }
        Ok(())
    })?;
    let (Some(minimum), Some(maximum)) = (minimum, maximum) else {
        return Err(PointError::input(
            "NO_VALUES",
            format!(
                "field '{}' has no values{}",
                field.field_id,
                request
                    .region
                    .as_deref()
                    .map(|region| format!(" in region '{region}'"))
                    .unwrap_or_default()
            ),
        ));
    };
    let locate = |(value, entity): (f64, usize)| {
        let mesh_entity = entity / per_entity;
        if nodal {
            AnalysisResultsExtremum {
                value,
                node: Some(mesh_entity),
                element: None,
                integration_point: None,
                position_m: mesh.nodes[mesh_entity],
            }
        } else {
            AnalysisResultsExtremum {
                value,
                node: None,
                element: Some(mesh_entity),
                integration_point: (field.location == AnalysisFieldLocation::IntegrationPoint
                    || per_entity > 1)
                    .then_some(entity % per_entity),
                position_m: mesh.corner_centroid(mesh_entity),
            }
        }
    };
    Ok(AnalysisResultsExtremaData {
        field_id: field.field_id.clone(),
        quantity: field.quantity,
        unit: field.unit.clone(),
        count,
        min: locate(minimum),
        max: locate(maximum),
    })
}

/// The nodes (`nodal`) or volume elements a region keeps, flagged in solver order. A solid
/// region keeps its elements and their nodes; a boundary region keeps its faces' nodes and the
/// elements adjacent to them. `region` is a canonical analysis selection id.
fn region_entities(mesh: &PointMesh, region: &str, nodal: bool) -> Result<Vec<bool>, PointError> {
    runmat_geometry_core::PersistentEntityId::validate_analysis_selection_id(region).map_err(
        |error| {
            PointError::input(
                "REGION_INVALID",
                format!("region '{region}' is not a canonical analysis selection id: {error}"),
            )
            .with("region", region)
        },
    )?;
    let topology = &mesh.artifact.topology;
    let names = |entity: &runmat_meshing_core::PersistentEntityId| {
        entity.analysis_selection_id().is_ok_and(|id| id == region)
    };
    let node_index = topology
        .nodes
        .iter()
        .enumerate()
        .map(|(index, node)| (node.node_id, index))
        .collect::<HashMap<_, _>>();
    let element_index = topology
        .volume_elements
        .iter()
        .enumerate()
        .map(|(index, element)| (element.element_id, index))
        .collect::<HashMap<_, _>>();
    let mut elements = vec![false; mesh.elements.len()];
    let mut nodes = vec![false; mesh.nodes.len()];
    let mut found = false;
    for (index, element) in topology.volume_elements.iter().enumerate() {
        if std::iter::once(&element.region_id)
            .chain(&element.provenance)
            .any(names)
        {
            found = true;
            elements[index] = true;
            for &node in &mesh.elements[index] {
                nodes[node] = true;
            }
        }
    }
    for face in &topology.boundary_faces {
        if face.provenance.iter().any(names) {
            found = true;
            for id in &face.node_ids {
                if let Some(&node) = node_index.get(id) {
                    nodes[node] = true;
                }
            }
            for id in &face.adjacent_volume_element_ids {
                if let Some(&element) = element_index.get(id) {
                    elements[element] = true;
                }
            }
        }
    }
    if !found {
        return Err(PointError::input(
            "REGION_NOT_FOUND",
            format!("no solid or boundary entity of the solver mesh belongs to region '{region}'"),
        )
        .with("region", region));
    }
    Ok(if nodal { nodes } else { elements })
}
