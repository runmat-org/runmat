//! `fea.results_probe`: the value of one result field at picked locations of the run's solver
//! mesh. A nodal field is evaluated at a point with the element's own shape functions (Tet4
//! barycentric, Tet10 quadratic Lagrange) at the point's natural coordinates, found by inverting
//! the element's geometric map: exactly for straight-sided elements and by Newton iteration for
//! curved quadratic ones. An element or integration-point field returns the element's value.
use super::super::*;
use super::point_field::{
    reduction, PointError, PointMesh, Reduction, SelectedField, ANALYSIS_RESULTS_PROBE_OPERATION,
    ANALYSIS_RESULTS_PROBE_OP_VERSION, PROBE,
};

#[cfg(test)]
#[path = "probe/tests.rs"]
mod tests;

/// Probe a saved run (its stored field pages).
pub fn analysis_results_probe_by_run_id_op(
    request: AnalysisResultsProbeRequest,
    context: OperationContext,
) -> Result<OperationEnvelope<AnalysisResultsProbeData>, OperationErrorEnvelope> {
    let run_id = request.run_id.clone();
    super::point_field::with_saved_results(PROBE, &context, &run_id, || {
        let field = SelectedField::saved(&request.run_id, &request.field_id, request.mode)
            .map_err(|error| error.envelope(PROBE, &context))?;
        probe(&field, &request, &context)
    })
}

/// Probe a run held by the current session (its in-memory fields).
pub fn analysis_results_probe_op(
    run_result: &AnalysisRunResult,
    request: AnalysisResultsProbeRequest,
    context: OperationContext,
) -> Result<OperationEnvelope<AnalysisResultsProbeData>, OperationErrorEnvelope> {
    let field = SelectedField::session(run_result, &request.field_id, request.mode)
        .map_err(|error| error.envelope(PROBE, &context))?;
    probe(&field, &request, &context)
}

fn probe(
    field: &SelectedField,
    request: &AnalysisResultsProbeRequest,
    context: &OperationContext,
) -> Result<OperationEnvelope<AnalysisResultsProbeData>, OperationErrorEnvelope> {
    let whole = |error: PointError| error.envelope(PROBE, context);
    let reduction = reduction(field, request.component, true).map_err(whole)?;
    let mesh = PointMesh::load(request.solver_mesh_artifact_path.as_deref()).map_err(whole)?;
    let per_entity = mesh.values_per_entity(field).map_err(whole)?;
    let second_side = mesh.second_side_elements(field);
    let second_side = second_side.as_deref();
    let data = match &request.at {
        AnalysisResultsProbeTarget::One(location) => AnalysisResultsProbeData::One(
            probe_location(field, second_side, &mesh, per_entity, reduction, location)
                .map_err(whole)?,
        ),
        AnalysisResultsProbeTarget::Many(locations) => {
            AnalysisResultsProbeData::Batch(AnalysisResultsProbeBatch {
                values: locations
                    .iter()
                    .map(|location| {
                        match probe_location(
                            field,
                            second_side,
                            &mesh,
                            per_entity,
                            reduction,
                            location,
                        ) {
                            Ok(value) => AnalysisResultsProbeSlot::Value(value),
                            Err(error) => {
                                AnalysisResultsProbeSlot::Error(AnalysisResultsProbeSlotError {
                                    error: error.envelope(PROBE, context),
                                })
                            }
                        }
                    })
                    .collect(),
            })
        }
    };
    Ok(OperationEnvelope::new(
        ANALYSIS_RESULTS_PROBE_OPERATION,
        ANALYSIS_RESULTS_PROBE_OP_VERSION,
        context,
        data,
    ))
}

/// `second_side` flags the volume elements that read the second side of a joint. A node has no
/// cell and reads the first side.
fn probe_location(
    field: &SelectedField,
    second_side: Option<&[bool]>,
    mesh: &PointMesh,
    per_entity: usize,
    reduction: Reduction,
    location: &AnalysisResultsProbeLocation,
) -> Result<AnalysisResultsProbeValue, PointError> {
    let value = |set: &[[f64; 2]], interpolation, element, node, nearest_node, distance, ips| {
        AnalysisResultsProbeValue {
            field_id: field.field_id.clone(),
            quantity: field.quantity,
            unit: field.unit.clone(),
            value: field.quantity_value(set, reduction),
            interpolation,
            element,
            node,
            nearest_node,
            distance_to_element_m: distance,
            integration_point_count: ips,
        }
    };
    match *location {
        AnalysisResultsProbeLocation::Node(AnalysisResultsProbeNode { node }) => {
            if node >= mesh.nodes.len() {
                return Err(PointError::input(
                    "NODE_OUT_OF_RANGE",
                    format!(
                        "node {node} is not in the solver mesh ({} nodes)",
                        mesh.nodes.len()
                    ),
                )
                .with("node", node)
                .with("node_count", mesh.nodes.len()));
            }
            if field.location != AnalysisFieldLocation::Node {
                return Err(PointError::input(
                    "LOCATION_UNSUPPORTED",
                    format!(
                        "field '{}' holds element values; probe it at an element point",
                        field.field_id
                    ),
                )
                .with("requested_field", &field.field_id));
            }
            let set = field.entity(node)?;
            Ok(value(
                &set,
                AnalysisResultsProbeInterpolation::Nodal,
                None,
                Some(node),
                node,
                0.0,
                None,
            ))
        }
        AnalysisResultsProbeLocation::ElementPoint(AnalysisResultsProbeElementPoint {
            element,
            point_m,
        }) => {
            let Some(element_nodes) = mesh.elements.get(element) else {
                return Err(PointError::input(
                    "ELEMENT_OUT_OF_RANGE",
                    format!(
                        "element {element} is not in the solver mesh ({} volume elements)",
                        mesh.elements.len()
                    ),
                )
                .with("element", element)
                .with("element_count", mesh.elements.len()));
            };
            if !point_m.iter().all(|c| c.is_finite()) {
                return Err(PointError::input(
                    "POINT_INVALID",
                    "point_m must be three finite coordinates in metres",
                ));
            }
            let positions = element_nodes
                .iter()
                .map(|&node| mesh.nodes[node])
                .collect::<Vec<_>>();
            let located = locate(&positions, point_m).map_err(|message| {
                PointError::input("ELEMENT_DEGENERATE", message).with("element", element)
            })?;
            if !located.on_element() {
                return Err(PointError::input(
                    "OUTSIDE_ELEMENT",
                    format!(
                        "point is {:.6e} m outside element {element} (tolerance {:.3e} m)",
                        located.distance_m, located.tolerance_m
                    ),
                )
                .with("element", element)
                .with("distance_to_element_m", located.distance_m)
                .with("tolerance_m", located.tolerance_m));
            }
            let nearest = element_nodes
                .iter()
                .copied()
                .min_by(|a, b| {
                    distance(mesh.nodes[*a], point_m).total_cmp(&distance(mesh.nodes[*b], point_m))
                })
                .expect("elements have nodes");
            if field.location == AnalysisFieldLocation::Node {
                let field = field.seen_by(second_side.is_some_and(|second| second[element]));
                let weights = shape_weights(positions.len(), located.barycentric);
                let mut set = vec![[0.0; 2]; field.components];
                for (&node, weight) in element_nodes.iter().zip(weights) {
                    for (total, part) in set.iter_mut().zip(field.entity(node)?) {
                        total[0] += weight * part[0];
                        total[1] += weight * part[1];
                    }
                }
                return Ok(value(
                    &set,
                    AnalysisResultsProbeInterpolation::ShapeFunctions,
                    Some(element),
                    None,
                    nearest,
                    located.distance_m,
                    None,
                ));
            }
            let mut set = vec![[0.0; 2]; field.components];
            for entity in element * per_entity..(element + 1) * per_entity {
                for (total, part) in set.iter_mut().zip(field.entity(entity)?) {
                    total[0] += part[0] / per_entity as f64;
                    total[1] += part[1] / per_entity as f64;
                }
            }
            let (interpolation, ips) = if per_entity == 1 {
                (AnalysisResultsProbeInterpolation::ElementConstant, None)
            } else {
                (
                    AnalysisResultsProbeInterpolation::IntegrationPointMean,
                    Some(per_entity),
                )
            };
            Ok(value(
                &set,
                interpolation,
                Some(element),
                None,
                nearest,
                located.distance_m,
                ips,
            ))
        }
    }
}

/// Where a point lies in one element.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct Located {
    /// Barycentric (natural) coordinates of the evaluated point; inside the element.
    pub barycentric: [f64; 4],
    /// Distance from the point to the element (zero inside). For a curved quadratic element
    /// whose point lies outside, the distance to the element image of the closest reference
    /// point, an upper bound on the true distance.
    pub distance_m: f64,
    /// Distance accepted as on the element: a relative tolerance on the element size plus the
    /// rounding of single-precision pick positions at the element's coordinates.
    pub tolerance_m: f64,
    /// The point lies on a curved element as a scene draws it: in the straight-sided element or
    /// on one of the flat triangles that stand for its curved faces ([`on_drawn_element`]).
    pub on_drawn_element: bool,
}

impl Located {
    /// Whether the point belongs to the element. A point picked on a drawn curved face lies
    /// beside the element by the depth of the face's curve; the evaluated point is on it.
    pub(super) fn on_element(&self) -> bool {
        self.distance_m <= self.tolerance_m || self.on_drawn_element
    }
}

const TETRAHEDRON_FACES: [[usize; 3]; 4] = [[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]];

const REFERENCE_CORNERS: [[f64; 3]; 4] = [
    [0.0, 0.0, 0.0],
    [1.0, 0.0, 0.0],
    [0.0, 1.0, 0.0],
    [0.0, 0.0, 1.0],
];

/// Locate `point` in the element with node positions `nodes` (4 corners, or 4 corners then the
/// midside nodes of edges 01, 12, 20, 03, 13, 23).
pub(super) fn locate(nodes: &[[f64; 3]], point: [f64; 3]) -> Result<Located, String> {
    let corners = [nodes[0], nodes[1], nodes[2], nodes[3]];
    let size = (0..4)
        .flat_map(|a| (a + 1..4).map(move |b| (a, b)))
        .map(|(a, b)| distance(corners[a], corners[b]))
        .fold(0.0, f64::max);
    let magnitude = nodes
        .iter()
        .chain(std::iter::once(&point))
        .flat_map(|p| p.iter())
        .fold(0.0_f64, |m, c| m.max(c.abs()));
    let tolerance_m = 1.0e-6 * size + 8.0 * f32::EPSILON as f64 * magnitude;
    let axes = [0, 1, 2].map(|k| sub(corners[k + 1], corners[0]));
    let volume = dot(axes[0], cross(axes[1], axes[2]));
    let threshold = 1.0e-12 * size.powi(3);
    if !volume.is_finite() || !threshold.is_finite() || volume.abs() <= threshold {
        return Err("the element has no volume".into());
    }
    let affine = solve_columns(axes, sub(point, corners[0])).ok_or("the element has no volume")?;
    let curved = nodes.len() == 10 && curvature(nodes) > 1.0e-12 * size;
    if !curved {
        let barycentric = barycentric_of(affine);
        if barycentric.iter().all(|&l| l >= 0.0) {
            return Ok(Located {
                barycentric,
                distance_m: 0.0,
                tolerance_m,
                on_drawn_element: false,
            });
        }
        let (closest, barycentric) = closest_point_on_tetrahedron(point, corners);
        return Ok(Located {
            barycentric,
            distance_m: distance(point, closest),
            tolerance_m,
            on_drawn_element: false,
        });
    }
    // Curved Tet10: Newton on x(xi) = sum N_i(xi) x_i, started from the straight-sided guess.
    let mut xi = affine;
    let mut converged = false;
    for _ in 0..50 {
        let barycentric = barycentric_of(xi);
        let weights =
            runmat_meshing_core::interpolation::tetrahedron10_lagrange_weights(barycentric);
        let mut residual = [0.0; 3];
        for (node, weight) in nodes.iter().zip(weights) {
            for axis in 0..3 {
                residual[axis] += weight * node[axis];
            }
        }
        let residual = sub(residual, point);
        if norm(residual) <= 1.0e-13 * size {
            converged = true;
            break;
        }
        let gradients = runmat_meshing_core::tetrahedron10_reference_gradients(barycentric);
        // Columns d x / d xi_k.
        let columns: [[f64; 3]; 3] = std::array::from_fn(|k| {
            std::array::from_fn(|axis| (0..10).map(|n| nodes[n][axis] * gradients[n][k]).sum())
        });
        let Some(step) = solve_columns(columns, residual) else {
            break;
        };
        for k in 0..3 {
            xi[k] -= step[k];
        }
        if !xi.iter().all(|v| v.is_finite()) || norm(xi) > 1.0e3 {
            break;
        }
        if norm(step) <= 1.0e-15 {
            converged = true;
            break;
        }
    }
    let map = |barycentric: [f64; 4]| {
        let weights =
            runmat_meshing_core::interpolation::tetrahedron10_lagrange_weights(barycentric);
        let mut p = [0.0; 3];
        for (node, weight) in nodes.iter().zip(weights) {
            for axis in 0..3 {
                p[axis] += weight * node[axis];
            }
        }
        p
    };
    if converged {
        let barycentric = barycentric_of(xi);
        if barycentric.iter().all(|&l| l >= 0.0) {
            return Ok(Located {
                barycentric,
                distance_m: 0.0,
                tolerance_m,
                on_drawn_element: false,
            });
        }
        let (_, clamped) = closest_point_on_tetrahedron(xi, REFERENCE_CORNERS);
        return Ok(Located {
            barycentric: clamped,
            distance_m: distance(point, map(clamped)),
            tolerance_m,
            on_drawn_element: on_drawn_element(nodes, point, tolerance_m),
        });
    }
    // No inverse (far outside a curved element): measure from the straight-sided element.
    let (closest, barycentric) = closest_point_on_tetrahedron(point, corners);
    Ok(Located {
        barycentric,
        distance_m: distance(point, closest).max(distance(point, map(barycentric))),
        tolerance_m,
        on_drawn_element: on_drawn_element(nodes, point, tolerance_m),
    })
}

/// Shape-function weights of a Tet4 or Tet10 element at barycentric `l`.
pub(super) fn shape_weights(node_count: usize, l: [f64; 4]) -> Vec<f64> {
    if node_count == 10 {
        runmat_meshing_core::interpolation::tetrahedron10_lagrange_weights(l).to_vec()
    } else {
        l.to_vec()
    }
}

/// Whether `point` lies, within `tolerance_m`, on a curved Tet10 as scenes draw it. A surface
/// draws each face as one flat triangle through its corners or as four through its corners and
/// midside nodes; a section draws flat pieces between the straight-sided and the curved element.
fn on_drawn_element(nodes: &[[f64; 3]], point: [f64; 3], tolerance_m: f64) -> bool {
    let corners = [nodes[0], nodes[1], nodes[2], nodes[3]];
    let (closest, _) = closest_point_on_tetrahedron(point, corners);
    if distance(point, closest) <= tolerance_m {
        return true;
    }
    let midside = |a: usize, b: usize| {
        runmat_meshing_core::TETRAHEDRON_MIDSIDE_EDGE_CORNERS
            .iter()
            .position(|edge| *edge == [a, b] || *edge == [b, a])
            .map(|edge| nodes[4 + edge])
            .expect("every corner pair is an edge")
    };
    TETRAHEDRON_FACES.iter().any(|&[a, b, c]| {
        let (ab, bc, ca) = (midside(a, b), midside(b, c), midside(c, a));
        [
            [nodes[a], ab, ca],
            [ab, nodes[b], bc],
            [ca, bc, nodes[c]],
            [ab, bc, ca],
        ]
        .into_iter()
        .any(|[p, q, r]| {
            distance(point, closest_point_on_triangle(point, p, q, r).0) <= tolerance_m
        })
    })
}

fn curvature(nodes: &[[f64; 3]]) -> f64 {
    runmat_meshing_core::TETRAHEDRON_MIDSIDE_EDGE_CORNERS
        .iter()
        .enumerate()
        .map(|(edge, [a, b])| {
            let midpoint = [0, 1, 2].map(|axis| 0.5 * (nodes[*a][axis] + nodes[*b][axis]));
            distance(nodes[4 + edge], midpoint)
        })
        .fold(0.0, f64::max)
}

fn barycentric_of(xi: [f64; 3]) -> [f64; 4] {
    [1.0 - xi[0] - xi[1] - xi[2], xi[0], xi[1], xi[2]]
}

/// The closest point of the tetrahedron to `point`, and its barycentric coordinates.
fn closest_point_on_tetrahedron(point: [f64; 3], corners: [[f64; 3]; 4]) -> ([f64; 3], [f64; 4]) {
    let axes = [0, 1, 2].map(|k| sub(corners[k + 1], corners[0]));
    if let Some(xi) = solve_columns(axes, sub(point, corners[0])) {
        let barycentric = barycentric_of(xi);
        if barycentric.iter().all(|&l| l >= 0.0) {
            return (point, barycentric);
        }
    }
    let mut best = (f64::INFINITY, point, [0.0; 4]);
    for face in TETRAHEDRON_FACES {
        let (closest, [u, v, w]) =
            closest_point_on_triangle(point, corners[face[0]], corners[face[1]], corners[face[2]]);
        let d = distance(point, closest);
        if d < best.0 {
            let mut barycentric = [0.0; 4];
            barycentric[face[0]] = u;
            barycentric[face[1]] = v;
            barycentric[face[2]] = w;
            best = (d, closest, barycentric);
        }
    }
    (best.1, best.2)
}

/// Closest point of triangle abc to p and its barycentric weights (a, b, c), by Voronoi regions.
fn closest_point_on_triangle(
    p: [f64; 3],
    a: [f64; 3],
    b: [f64; 3],
    c: [f64; 3],
) -> ([f64; 3], [f64; 3]) {
    let at =
        |u: f64, v: f64, w: f64| ([0, 1, 2].map(|k| u * a[k] + v * b[k] + w * c[k]), [u, v, w]);
    let ab = sub(b, a);
    let ac = sub(c, a);
    let ap = sub(p, a);
    let d1 = dot(ab, ap);
    let d2 = dot(ac, ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return at(1.0, 0.0, 0.0);
    }
    let bp = sub(p, b);
    let d3 = dot(ab, bp);
    let d4 = dot(ac, bp);
    if d3 >= 0.0 && d4 <= d3 {
        return at(0.0, 1.0, 0.0);
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = d1 / (d1 - d3);
        return at(1.0 - v, v, 0.0);
    }
    let cp = sub(p, c);
    let d5 = dot(ab, cp);
    let d6 = dot(ac, cp);
    if d6 >= 0.0 && d5 <= d6 {
        return at(0.0, 0.0, 1.0);
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w = d2 / (d2 - d6);
        return at(1.0 - w, 0.0, w);
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return at(0.0, 1.0 - w, w);
    }
    let denominator = 1.0 / (va + vb + vc);
    let v = vb * denominator;
    let w = vc * denominator;
    at(1.0 - v - w, v, w)
}

/// Solve `[c0 c1 c2] x = rhs` by Cramer's rule; `None` when the columns are singular.
fn solve_columns(columns: [[f64; 3]; 3], rhs: [f64; 3]) -> Option<[f64; 3]> {
    let det = dot(columns[0], cross(columns[1], columns[2]));
    if det == 0.0 || !det.is_finite() {
        return None;
    }
    Some([
        dot(rhs, cross(columns[1], columns[2])) / det,
        dot(columns[0], cross(rhs, columns[2])) / det,
        dot(columns[0], cross(columns[1], rhs)) / det,
    ])
}

fn sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn norm(a: [f64; 3]) -> f64 {
    dot(a, a).sqrt()
}

fn distance(a: [f64; 3], b: [f64; 3]) -> f64 {
    norm(sub(a, b))
}
