//! Equivalent currents around the antenna and their images.
use super::super::response::FieldEvaluator;
use super::super::space::{cross, tet_rule};
use super::super::{c64, invalid, FullWaveError, FullWaveProblem, PortSupport, WaveMaterial};
use serde::{Deserialize, Serialize};
use std::collections::HashSet;

/// Boundary condition the model carries on a cutting plane.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WallKind {
    /// Tangential E = 0.
    Electric,
    /// Tangential H = 0 (the natural condition).
    Magnetic,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PlaneRole {
    /// The full structure continues behind the plane as a mirror copy.
    Symmetry,
    /// The plane is an infinite conductor; the modelled side is the whole structure.
    Ground,
}

/// A plane `x[axis] = offset_m` that bounds the modelled region.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SymmetryPlane {
    pub axis: usize,
    pub offset_m: f64,
    pub wall: WallKind,
    pub role: PlaneRole,
}

impl SymmetryPlane {
    pub fn symmetry(axis: usize, wall: WallKind) -> Self {
        Self {
            axis,
            offset_m: 0.0,
            wall,
            role: PlaneRole::Symmetry,
        }
    }

    pub fn ground(axis: usize) -> Self {
        Self {
            axis,
            offset_m: 0.0,
            wall: WallKind::Electric,
            role: PlaneRole::Ground,
        }
    }
}

/// Current elements J dV and M dV at one quadrature point.
#[derive(Debug, Clone, Copy)]
pub(super) struct CurrentElement {
    pub position: [f64; 3],
    pub electric: [c64; 3],
    pub magnetic: [c64; 3],
}

pub(super) fn validate_planes(planes: &[SymmetryPlane]) -> Result<(), FullWaveError> {
    for (i, plane) in planes.iter().enumerate() {
        if plane.axis > 2 || !plane.offset_m.is_finite() {
            return Err(invalid(
                "a symmetry plane needs axis 0, 1 or 2 and a finite offset",
            ));
        }
        if planes[..i].iter().any(|p| p.axis == plane.axis) {
            return Err(invalid("two symmetry planes share one axis"));
        }
        if plane.role == PlaneRole::Ground && plane.wall != WallKind::Electric {
            return Err(invalid("a ground plane is an electric wall"));
        }
    }
    Ok(())
}

/// Number of copies of the modelled region that make up the full structure.
pub(super) fn multiplicity(planes: &[SymmetryPlane]) -> f64 {
    planes
        .iter()
        .filter(|p| p.role == PlaneRole::Symmetry)
        .map(|_| 2.0)
        .product()
}

/// Equivalent currents of the modelled region and of every image.
///
/// With a cutoff χ that is 1 around the source and falls to 0 on the boundary of
/// `flux_region`, the reciprocity integral over a closed surface becomes one over the layer
/// where χ falls: −∇χ dV replaces n̂ dS, so J = −∇χ × H and M = ∇χ × E are volume currents.
/// For the exact field the two are equal, since every level surface of χ encloses the
/// source. For the finite-element field the volume form is a bounded functional of the
/// energy space and converges at twice the rate of the field, while a surface integral
/// needs traces of curl E that the space does not control (Monk and Süli, "The adaptive
/// computation of far-field patterns by a posteriori error estimation of linear
/// functionals", *SIAM J. Numer. Anal.* 36(1), 1998). χ is linear on each element and falls
/// across the outermost layer of elements.
pub(super) fn equivalent_currents(
    problem: &FullWaveProblem,
    evaluator: &FieldEvaluator<'_>,
    coefficients: &[c64],
    frequency_hz: f64,
    planes: &[SymmetryPlane],
) -> Result<Vec<CurrentElement>, FullWaveError> {
    validate_planes(planes)?;
    if problem.flux_region.is_empty() {
        return Err(invalid(
            "a far field needs `flux_region`, whose boundary is the Huygens surface",
        ));
    }
    let nodes = &problem.mesh.nodes;
    let scale = nodes.iter().flatten().fold(0.0_f64, |m, v| m.max(v.abs()));
    let on_plane = |corners: &[usize]| {
        planes.iter().any(|p| {
            corners
                .iter()
                .all(|&n| (nodes[n][p.axis] - p.offset_m).abs() <= 1e-9 * scale)
        })
    };
    let mut outer = HashSet::new();
    for facet in evaluator.flux_surface()? {
        if on_plane(&facet.triangle) {
            continue; // The image surface closes here.
        }
        if evaluator.adjacent_tets(facet.triangle)?.len() < 2 {
            return Err(invalid(
                "the Huygens surface touches the mesh boundary away from a declared symmetry or ground plane",
            ));
        }
        outer.extend(facet.triangle);
    }
    let rule = tet_rule(3);
    let mut elements = Vec::new();
    for &tet in &problem.flux_region {
        let corners = problem.mesh.tets[tet];
        if !corners.iter().any(|n| outer.contains(n)) {
            continue;
        }
        if problem.materials[problem.mesh.tet_material[tet]] != WaveMaterial::VACUUM {
            return Err(FullWaveError::Unsupported(
                "the outermost layer of `flux_region` must be vacuum: the transform uses the free-space Green's function, so a substrate or body may not cross it".into(),
            ));
        }
        if evaluator
            .conducting_edges(tet)
            .iter()
            .any(|edge| !on_plane(edge))
            || problem.ports.iter().any(|port| match &port.support {
                PortSupport::Volume(tets) => tets.contains(&tet),
                PortSupport::Surface(_) => false,
            })
        {
            return Err(invalid(
                "a conductor or port reaches the outermost layer of `flux_region`; leave at least one layer of empty elements around the antenna",
            ));
        }
        let (gradients, volume) = evaluator.linear_gradients(tet);
        // −∇χ, with χ = 1 at the nodes inside.
        let mut normal = [0.0; 3];
        for (node, gradient) in corners.iter().zip(gradients) {
            if !outer.contains(node) {
                for k in 0..3 {
                    normal[k] -= gradient[k];
                }
            }
        }
        if normal == [0.0; 3] {
            continue;
        }
        for (lambda, weight) in &rule {
            let (e, h) = evaluator.fields(coefficients, frequency_hz, tet, lambda)?;
            let w = weight * volume;
            elements.push(CurrentElement {
                position: evaluator.position(tet, lambda),
                electric: cross_real(normal, h).map(|v| v * w),
                magnetic: cross_real(normal, e).map(|v| -v * w),
            });
        }
    }
    Ok(with_images(elements, planes))
}

fn cross_real(n: [f64; 3], v: [c64; 3]) -> [c64; 3] {
    let re = cross(n, v.map(|x| x.re));
    let im = cross(n, v.map(|x| x.im));
    std::array::from_fn(|k| c64::new(re[k], im[k]))
}

/// Append the mirror image across each plane in turn, so two or three planes compose.
///
/// Across an electric wall the tangential components of J reverse and the normal one is
/// kept; M does the opposite. A magnetic wall exchanges the two rules.
pub(super) fn with_images(
    mut elements: Vec<CurrentElement>,
    planes: &[SymmetryPlane],
) -> Vec<CurrentElement> {
    for plane in planes {
        let images: Vec<CurrentElement> = elements
            .iter()
            .map(|element| {
                let mut image = *element;
                image.position[plane.axis] = 2.0 * plane.offset_m - element.position[plane.axis];
                for k in 0..3 {
                    let normal = k == plane.axis;
                    let keeps_electric = normal == (plane.wall == WallKind::Electric);
                    if !keeps_electric {
                        image.electric[k] = -image.electric[k];
                    } else {
                        image.magnetic[k] = -image.magnetic[k];
                    }
                }
                image
            })
            .collect();
        elements.extend(images);
    }
    elements
}
