//! Plain geometry for a whole-file script import. Keep kernel handles inside regeneration.
use super::{assembly_report, part_report, MassReport};
use crate::runtime::{
    regen_diagnostics, regenerate_part_configured_in_files, resolve_assembly_in, Diagnostic, Files,
};
use runmat_cad::assembly::model::DefinitionKind;
use runmat_cad::assembly::source::Aabb;
use runmat_cad::regen::engine::LiveBody;
use runmat_cad::regen::kernel::Transform;
use std::collections::BTreeMap;

#[derive(Clone, Copy)]
pub(super) struct Surface {
    area: f64,
    bbox: Aabb,
}

impl Surface {
    pub(super) fn of(bodies: &[&LiveBody]) -> Self {
        let mut bbox = Aabb::EMPTY;
        let mut area = 0.0;
        for face in bodies.iter().flat_map(|b| &b.topology.faces) {
            area += face.geom.area;
            bbox.include(face.geom.bbox_min);
            bbox.include(face.geom.bbox_max);
        }
        Self { area, bbox }
    }
}

pub struct Occurrence {
    pub name: String,
    pub path: String,
    pub file: String,
    pub local: Transform,
    pub world: Transform,
    pub bbox: Aabb,
}

pub struct Output {
    pub volume: f64,
    pub area: f64,
    pub mass: Result<f64, String>,
}

#[derive(Default)]
pub struct Geometry {
    pub ok: bool,
    pub diagnostic_count: usize,
    pub diagnostics: Vec<String>,
    pub mass: Option<MassReport>,
    pub outputs: BTreeMap<String, Output>,
    pub published: BTreeMap<String, f64>,
    pub area: Option<f64>,
    pub bbox: Option<Aabb>,
    pub region_areas: BTreeMap<String, f64>,
    pub occurrences: Vec<Occurrence>,
}

impl Geometry {
    fn status(diagnostics: &[Diagnostic]) -> Self {
        Self {
            ok: diagnostics.iter().all(|d| d.severity != "error"),
            diagnostic_count: diagnostics.len(),
            diagnostics: diagnostics
                .iter()
                .map(|d| format!("{}: {}", d.path, d.message))
                .collect(),
            ..Self::default()
        }
    }
}

/// Regenerate once at defaults. Unknown density does not make the geometry invalid.
pub fn geometry(path: &str, text: &str, files: &Files) -> Geometry {
    if path.ends_with(".assembly") {
        return assembly(path, text, files);
    }
    let part = match regenerate_part_configured_in_files(path, text, files, None) {
        Ok(part) => part,
        Err(d) => {
            return Geometry {
                ok: false,
                ..Geometry::status(&d)
            }
        }
    };
    let mut out = Geometry::status(&regen_diagnostics(path, &part));
    if !out.ok {
        return out;
    }
    match part_report(path, text, files, None, &part) {
        Ok((mass, surface)) => {
            out.mass = Some(mass);
            out.area = Some(surface.area);
            out.bbox = Some(surface.bbox);
        }
        Err(e) => {
            out.diagnostics.push(e);
            out.diagnostic_count += 1;
            out.ok = false;
            return out;
        }
    }
    for (name, target) in &part.result.publishes {
        match target {
            Ok(target) => {
                if let Some(q) = &target.value {
                    out.published.insert(name.to_string(), q.si);
                }
            }
            Err(e) => {
                out.ok = false;
                out.diagnostic_count += 1;
                out.diagnostics.push(format!("{name}: {e}"));
            }
        }
    }
    // The mass report describes the first output. Reuse that integration
    // and select each further body from the same regenerated topology.
    if let (Some(first), Some(report)) = (part.document.parts.first(), &out.mass) {
        out.outputs.insert(
            first.name.to_string(),
            Output {
                volume: report.volume,
                area: out.area.unwrap_or_default(),
                mass: report.total.as_ref().map(|m| m.mass).ok_or_else(|| {
                    report
                        .unknown
                        .clone()
                        .unwrap_or_else(|| "unknown density".into())
                }),
            },
        );
    }
    if part.document.parts.len() > 1 {
        let mut sources = files.clone();
        sources.insert(path.to_owned(), text.to_owned());
        let materials = super::declared(path, &sources);
        let mut doc = part.document.clone();
        for index in 1..doc.parts.len() {
            doc.parts.swap(0, index);
            let name = doc.parts[0].name.to_string();
            match super::integrate(&doc, &part.result, part.kernel.as_ref(), &materials) {
                Ok(body) => {
                    out.outputs.insert(
                        name,
                        Output {
                            volume: body.unit.volume,
                            area: body.surface.area,
                            mass: body.density.map(|(density, _)| body.unit.volume * density),
                        },
                    );
                }
                Err(e) => {
                    out.ok = false;
                    out.diagnostic_count += 1;
                    out.diagnostics.push(format!("{name}: {e}"));
                }
            }
            doc.parts.swap(0, index);
        }
    }
    // Face membership comes from the resolved regions, area from exact kernel topology.
    for body in &part.display.bodies {
        let topology = &part.result.state.bodies[body.index as usize].topology;
        for face in &body.faces {
            for name in &face.regions {
                let scope = part
                    .document
                    .regions
                    .iter()
                    .find(|r| r.name.as_str() == name)
                    .and_then(|r| r.body.as_ref());
                if scope.is_some_and(|b| body.reference.as_deref() != Some(&b.to_string())) {
                    continue;
                }
                *out.region_areas.entry(name.clone()).or_default() +=
                    topology.faces[face.index as usize].geom.area;
            }
        }
    }
    out
}

fn assembly(path: &str, text: &str, files: &Files) -> Geometry {
    let resolution = match resolve_assembly_in(path, text, files, None) {
        Ok(r) => r,
        Err(d) => {
            return Geometry {
                ok: false,
                ..Geometry::status(&d)
            }
        }
    };
    let mut out = Geometry::status(&resolution.problems);
    let resolved = &resolution.resolved;
    let nodes = &resolved.nodes;
    if !out.ok || nodes.iter().any(|n| n.failed) || !resolution.unbuilt.is_empty() {
        out.ok = false;
        return out;
    }
    let mut surfaces = vec![None; nodes.len()];
    out.mass = Some(assembly_report(&resolution, files, None, |id, surface| {
        surfaces[id] = Some(surface);
    }));
    // Nodes follow their parents. Union child boxes in root coordinates so a nested
    // assembly doesn't accumulate an extra axis-alignment expansion at each level.
    let mut boxes = vec![Aabb::EMPTY; nodes.len()];
    let mut area = Some(0.0);
    for (id, node) in nodes.iter().enumerate().rev() {
        let Some(parent) = node.parent else { continue };
        if let Some(surface) = surfaces[id] {
            boxes[id] = surface.bbox.transformed(&node.world);
            area = area.map(|a| a + surface.area);
        } else if node.definition.kind != DefinitionKind::Assembly {
            // Reference geometry and circuit boards need not have a solid integration.
            if !node.reference {
                area = None;
            }
            if let Some(b) = resolution
                .displays
                .get(&node.source_key())
                .and_then(|d| d.bounds.as_ref())
            {
                boxes[id] =
                    Aabb::new(b.min.map(f64::from), b.max.map(f64::from)).transformed(&node.world);
            }
        }
        boxes[parent as usize] = boxes[parent as usize].union(&boxes[id]);
    }
    out.area = area;
    out.bbox = boxes.first().copied().filter(|b| !b.is_empty());
    for (id, node) in nodes.iter().enumerate().skip(1) {
        out.occurrences.push(Occurrence {
            name: node.segment.to_string(),
            path: resolved.path(id as u32),
            file: node.source_key(),
            local: node.local,
            world: node.world,
            bbox: boxes[id],
        });
    }
    out
}
