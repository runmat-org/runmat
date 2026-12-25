//! True extrema of a published field, read from every stored value of the solution (every
//! node, element or integration point), never from the drawn surface. A figure's legend and
//! its reported peak come from here, so surface sampling, element averaging for display and
//! export compaction cannot hide or move the peak.

use super::second_side::{self, seen_by};
use super::{load_field, AnalysisFieldLocation, AnalysisFieldSelection, FIELD_PAGE_VALUES};
use serde::Serialize;

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct FieldExtremum {
    /// The magnitude (vector norm, complex modulus) of one stored value set.
    pub value: f64,
    /// Zero-based node, element or integration-point index in the solver's order.
    pub entity: usize,
    /// The solver node or element (an integration point's element) holding the value.
    pub mesh_entity: usize,
    /// Node coordinates, or the element's corner centroid, in metres.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub position_m: Option<[f64; 3]>,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct FieldExtrema {
    pub minimum: FieldExtremum,
    pub maximum: FieldExtremum,
    /// `node` or `element`; element fields may hold several integration points per element.
    pub location: AnalysisFieldLocation,
    pub values_per_mesh_entity: usize,
}

/// Scan the whole field page by page. `nodes` are solver node coordinates in solver order and
/// `elements` the corner-node indices of each volume element, when the run's mesh is known.
pub fn field_extrema(
    run_id: &str,
    selection: &AnalysisFieldSelection,
    nodes: Option<&[[f64; 3]]>,
    elements: Option<&[Vec<usize>]>,
) -> Result<FieldExtrema, String> {
    field_extrema_counted(run_id, selection, nodes, elements, None, None)
}

/// [`field_extrema`] over the nodes or elements `counted` keeps (every one without it): the
/// extremes of the bodies a view draws in field colour
/// ([`super::regions::ViewRegions::counted_entities`]). A node of a joint with a temperature on
/// each side has two values, and each counts where a kept element of its side touches the node;
/// `solver_mesh`, the run's solver mesh artifact, tells the sides apart for `counted`.
pub fn field_extrema_counted(
    run_id: &str,
    selection: &AnalysisFieldSelection,
    nodes: Option<&[[f64; 3]]>,
    elements: Option<&[Vec<usize>]>,
    counted: Option<&super::regions::CountedEntities>,
    solver_mesh: Option<&str>,
) -> Result<FieldExtrema, String> {
    let field = load_field(run_id, selection)?;
    let entities = field.value_count / field.components;
    let mesh_entities = match field.location {
        AnalysisFieldLocation::Node => nodes.map(<[_]>::len),
        _ => elements.map(<[_]>::len),
    };
    let per_entity = mesh_entities
        .filter(|&count| count > 0 && entities % count == 0)
        .map_or(1, |count| entities / count);
    let mut minimum: Option<(f64, usize)> = None;
    let mut maximum: Option<(f64, usize)> = None;
    let entities_per_page = (FIELD_PAGE_VALUES / field.components).max(1);
    // Without `counted` every node counts, on both sides of a joint.
    let sides = match (&field.second_side, counted, elements) {
        (Some(_), Some(counted), Some(elements)) => {
            Some(side_nodes(run_id, solver_mesh, counted, elements)?)
        }
        _ => None,
    };
    for on_second_side in [false, true] {
        if on_second_side && field.second_side.is_none() {
            break;
        }
        let values_of = seen_by(&field, field.second_side.as_deref(), on_second_side);
        let mut entity = 0;
        while entity < entities {
            let count = entities_per_page.min(entities - entity);
            let values = values_of.range(entity * field.components, count * field.components)?;
            for (offset, set) in values.chunks_exact(field.components).enumerate() {
                let value = if field.components == 1 {
                    set[0]
                } else {
                    set.iter().map(|v| v * v).sum::<f64>().sqrt()
                };
                if !value.is_finite() {
                    return Err(format!("field '{}' has a non-finite value", field.label));
                }
                let index = entity + offset;
                let kept = counted.is_none_or(|counted| match field.location {
                    AnalysisFieldLocation::Node => match &sides {
                        Some(sides) => sides[usize::from(on_second_side)][index / per_entity],
                        None => counted.counts_node(index / per_entity),
                    },
                    _ => counted.counts_element(index / per_entity),
                });
                if !kept {
                    continue;
                }
                if minimum.is_none_or(|(best, _)| value < best) {
                    minimum = Some((value, index));
                }
                if maximum.is_none_or(|(best, _)| value > best) {
                    maximum = Some((value, index));
                }
            }
            entity += count;
        }
    }
    let locate = |(value, index): (f64, usize)| {
        let mesh_entity = index / per_entity;
        let position_m = match field.location {
            AnalysisFieldLocation::Node => nodes.and_then(|nodes| nodes.get(mesh_entity).copied()),
            _ => elements
                .and_then(|elements| elements.get(mesh_entity))
                .zip(nodes)
                .and_then(|(corners, nodes)| centroid(corners, nodes)),
        };
        FieldExtremum {
            value,
            entity: index,
            mesh_entity,
            position_m,
        }
    };
    let (Some(minimum), Some(maximum)) = (minimum, maximum) else {
        return Err(format!(
            "field '{}' has no values in the regions the view draws",
            field.label
        ));
    };
    Ok(FieldExtrema {
        minimum: locate(minimum),
        maximum: locate(maximum),
        location: field.location,
        values_per_mesh_entity: per_entity,
    })
}

/// The nodes the kept elements of the first and of the second side touch.
fn side_nodes(
    run_id: &str,
    solver_mesh: Option<&str>,
    counted: &super::regions::CountedEntities,
    elements: &[Vec<usize>],
) -> Result<[Vec<bool>; 2], String> {
    let bodies = second_side::of_run(run_id)?.map_or(Vec::new(), |side| side.bodies);
    let path = solver_mesh.ok_or("the run's solver mesh is needed to read a joint's two sides")?;
    let mesh =
        super::super::solver_mesh_artifact::load_solver_mesh_artifact(std::path::Path::new(path))
            .map_err(|error| error.to_string())?;
    let mut sides = [(); 2].map(|_| vec![false; mesh.topology.nodes.len()]);
    let on_second_side = second_side::elements(&mesh, &bodies);
    for (element, (nodes, second)) in elements.iter().zip(on_second_side).enumerate() {
        if counted.counts_element(element) {
            for &node in nodes {
                sides[usize::from(second)][node] = true;
            }
        }
    }
    Ok(sides)
}

fn centroid(corners: &[usize], nodes: &[[f64; 3]]) -> Option<[f64; 3]> {
    if corners.is_empty() {
        return None;
    }
    let mut sum = [0.0; 3];
    for &corner in corners {
        let node = nodes.get(corner)?;
        for axis in 0..3 {
            sum[axis] += node[axis];
        }
    }
    Some(sum.map(|value| value / corners.len() as f64))
}

/// Solver node coordinates and each volume element's node indices, in solver order, from the
/// run's canonical solver mesh artifact.
pub type SolverMeshEntities = (Vec<[f64; 3]>, Vec<Vec<usize>>);

pub fn solver_mesh_entities(path: &str) -> Result<SolverMeshEntities, String> {
    let mesh =
        super::super::solver_mesh_artifact::load_solver_mesh_artifact(std::path::Path::new(path))
            .map_err(|error| error.to_string())?;
    let index_by_id = mesh
        .topology
        .nodes
        .iter()
        .enumerate()
        .map(|(index, node)| (node.node_id, index))
        .collect::<std::collections::HashMap<_, _>>();
    let nodes = mesh
        .topology
        .nodes
        .iter()
        .map(|node| node.coordinates_m.canonical_value())
        .collect();
    let elements = mesh
        .topology
        .volume_elements
        .iter()
        .map(|element| {
            element
                .node_ids
                .iter()
                .map(|id| {
                    index_by_id
                        .get(id)
                        .copied()
                        .ok_or("element node is missing")
                })
                .collect::<Result<Vec<_>, _>>()
        })
        .collect::<Result<Vec<_>, _>>()?;
    Ok((nodes, elements))
}
