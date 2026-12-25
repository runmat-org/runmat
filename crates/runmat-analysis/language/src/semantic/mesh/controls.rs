//! Local controls inside a `tetrahedra` request: `refine` sizes and `boundary_layer` wall layers.
use super::coded_diagnostic::coded;
use super::{
    assignment, missing, optional_integer, optional_scalar, required_length, CheckedFeaDeclaration,
    CheckedFeaStatement, CheckedFeaStatementKind, FeaDiagnostic,
};
use crate::BoundFeaProgram;
use runmat_analysis_core::AuthoredRegionSource;
use runmat_geometry_core::{GeometryDefinitionRef, GeometryRegionRole};
use runmat_meshing_core::{MeshBoundaryLayerControl, MeshSizeControl, MeshSizeControlTarget};
use std::collections::BTreeMap;

/// Default ratio between consecutive wall-layer heights.
pub(super) const DEFAULT_BOUNDARY_LAYER_GROWTH: f64 = 1.2;

/// `refine <name> { on = geometry.<g>.region.<r>  target_size = <length> }` blocks of a
/// `tetrahedra` request: one local size control per named solid, face or edge region.
pub(super) fn refine_name(header: &str) -> Option<&str> {
    control_name(header, "refine")
}

/// `boundary_layer <name> { on = <face region>  first_height = <length>  growth = <ratio>
/// layers = <count> }` blocks of a `tetrahedra` request: graded wall layers on one face region.
pub(super) fn boundary_layer_name(header: &str) -> Option<&str> {
    control_name(header, "boundary_layer")
}

fn control_name<'a>(header: &'a str, keyword: &str) -> Option<&'a str> {
    let mut words = header.split_whitespace();
    match (words.next(), words.next(), words.next()) {
        (Some(word), Some(name), None) if word == keyword => Some(name),
        _ => None,
    }
}

/// The named region `on` of a control block selects, with its role, when it is a region of the
/// meshed geometry with one of the `accepted` roles.
fn control_region(
    bound: &BoundFeaProgram,
    declaration: &CheckedFeaDeclaration,
    geometry: &GeometryDefinitionRef,
    control: &str,
    body: &[CheckedFeaStatement],
    accepted: &[GeometryRegionRole],
    diagnostics: &mut Vec<FeaDiagnostic>,
) -> Option<(String, GeometryRegionRole)> {
    let Some(on) = assignment(body, "on") else {
        missing(declaration, &format!("on` in `{control}"), diagnostics);
        return None;
    };
    match super::super::model::region_source(bound, declaration, on, diagnostics)? {
        AuthoredRegionSource::Geometry(region) => {
            if region.module_path != geometry.module_path
                || region.geometry_id != geometry.geometry_id
            {
                coded(
                    declaration,
                    on.span,
                    "fea.semantic.mesh.control_region",
                    format!(
                        "{control} selects a region of geometry `{}`, not the meshed geometry `{}`",
                        region.geometry_id, geometry.geometry_id
                    ),
                    diagnostics,
                );
                return None;
            }
            if !accepted.contains(&region.role) {
                let mut roles = accepted
                    .iter()
                    .map(|role| format!("{role:?}").to_lowercase())
                    .collect::<Vec<_>>();
                let last = roles.pop().unwrap_or_default();
                let roles = if roles.is_empty() {
                    last
                } else {
                    format!("{} or {last}", roles.join(", "))
                };
                coded(
                    declaration,
                    on.span,
                    "fea.semantic.mesh.control_region",
                    format!(
                        "{control} requires a {roles} region, not a {:?} region",
                        region.role
                    ),
                    diagnostics,
                );
                return None;
            }
            Some((region.region_id, region.role))
        }
        AuthoredRegionSource::ModelInput(_) => {
            coded(
                declaration,
                on.span,
                "fea.semantic.mesh.control_region",
                format!("{control} requires a geometry region, not an input"),
                diagnostics,
            );
            None
        }
    }
}

/// Names only the members a control block accepts.
fn reject_members(
    declaration: &CheckedFeaDeclaration,
    control: &str,
    body: &[CheckedFeaStatement],
    members: &[&str],
    diagnostics: &mut Vec<FeaDiagnostic>,
) {
    for member in body {
        match &member.kind {
            CheckedFeaStatementKind::Assignment { target, .. }
                if target.len() == 1 && members.contains(&target[0].as_str()) => {}
            _ => coded(
                declaration,
                member.span,
                "fea.semantic.mesh.control_setting",
                format!(
                    "{control} accepts only {}",
                    members
                        .iter()
                        .map(|member| format!("`{member}`"))
                        .collect::<Vec<_>>()
                        .join(", ")
                ),
                diagnostics,
            ),
        }
    }
}

/// Control blocks with a name, in source order.
fn blocks(
    statements: &[CheckedFeaStatement],
    name: fn(&str) -> Option<&str>,
) -> impl Iterator<Item = (&CheckedFeaStatement, &str, &[CheckedFeaStatement])> {
    statements.iter().filter_map(move |statement| {
        let CheckedFeaStatementKind::Block {
            header,
            statements: body,
            ..
        } = &statement.kind
        else {
            return None;
        };
        Some((statement, name(header)?, body.as_slice()))
    })
}

pub(super) fn size_controls(
    bound: &BoundFeaProgram,
    declaration: &CheckedFeaDeclaration,
    geometry: &GeometryDefinitionRef,
    statements: &[CheckedFeaStatement],
    global_size_m: Option<f64>,
    diagnostics: &mut Vec<FeaDiagnostic>,
) -> Vec<MeshSizeControl> {
    let mut controls = BTreeMap::<String, MeshSizeControl>::new();
    let mut regions = BTreeMap::<String, String>::new();
    for (statement, name, body) in blocks(statements, refine_name) {
        let errors = diagnostics.len();
        let control = format!("refine `{name}`");
        reject_members(
            declaration,
            &control,
            body,
            &["on", "target_size"],
            diagnostics,
        );
        if assignment(body, "on").is_none() {
            missing(declaration, &format!("on` in `refine {name}"), diagnostics);
            continue;
        }
        let target = control_region(
            bound,
            declaration,
            geometry,
            &control,
            body,
            &[
                GeometryRegionRole::Solid,
                GeometryRegionRole::Face,
                GeometryRegionRole::Edge,
            ],
            diagnostics,
        )
        .map(|(region, role)| {
            let target = match role {
                GeometryRegionRole::Solid => MeshSizeControlTarget::Solid,
                GeometryRegionRole::Face => MeshSizeControlTarget::Face,
                _ => MeshSizeControlTarget::Edge,
            };
            (region, target)
        });
        let size = required_length(declaration, body, "target_size", diagnostics);
        let (Some((region_id, target)), Some(size)) = (target, size) else {
            continue;
        };
        if diagnostics.len() != errors {
            continue;
        }
        if !size.is_finite() || size <= 0.0 {
            coded(
                declaration,
                statement.span,
                "fea.semantic.mesh.control_size",
                format!("refine `{name}` target_size must be positive"),
                diagnostics,
            );
            continue;
        }
        if global_size_m.is_some_and(|global| size >= global) {
            coded(
                declaration,
                statement.span,
                "fea.semantic.mesh.control_size",
                format!(
                    "refine `{name}` target_size must be smaller than the mesh target_size; \
                     local controls refine, and the smallest requested size wins where controls meet"
                ),
                diagnostics,
            );
            continue;
        }
        if let Some(previous) = regions.insert(region_id.clone(), name.to_string()) {
            coded(
                declaration,
                statement.span,
                "fea.semantic.mesh.control_conflict",
                format!(
                    "refine `{name}` and refine `{previous}` both control region `{region_id}`"
                ),
                diagnostics,
            );
            continue;
        }
        if controls.contains_key(name) {
            coded(
                declaration,
                statement.span,
                "fea.semantic.mesh.control_conflict",
                format!("duplicate refine `{name}`"),
                diagnostics,
            );
            continue;
        }
        controls.insert(
            name.to_string(),
            MeshSizeControl {
                control_id: name.to_string(),
                region_id,
                target,
                target_size_m: size,
            },
        );
    }
    controls.into_values().collect()
}

pub(super) fn boundary_layers(
    bound: &BoundFeaProgram,
    declaration: &CheckedFeaDeclaration,
    geometry: &GeometryDefinitionRef,
    statements: &[CheckedFeaStatement],
    global_size_m: Option<f64>,
    diagnostics: &mut Vec<FeaDiagnostic>,
) -> Vec<MeshBoundaryLayerControl> {
    let mut controls = BTreeMap::<String, MeshBoundaryLayerControl>::new();
    let mut regions = BTreeMap::<String, String>::new();
    for (statement, name, body) in blocks(statements, boundary_layer_name) {
        let errors = diagnostics.len();
        let control = format!("boundary_layer `{name}`");
        reject_members(
            declaration,
            &control,
            body,
            &["on", "first_height", "growth", "layers"],
            diagnostics,
        );
        let region = control_region(
            bound,
            declaration,
            geometry,
            &control,
            body,
            &[GeometryRegionRole::Face],
            diagnostics,
        );
        let first_height = required_length(declaration, body, "first_height", diagnostics);
        let growth = optional_scalar(declaration, body, "growth", diagnostics);
        let layers = optional_integer(declaration, body, "layers", diagnostics);
        if assignment(body, "layers").is_none() {
            missing(
                declaration,
                &format!("layers` in `boundary_layer {name}"),
                diagnostics,
            );
        }
        let (Some((region_id, _)), Some(first_height), Some(layers)) =
            (region, first_height, layers)
        else {
            continue;
        };
        if diagnostics.len() != errors {
            continue;
        }
        let growth = growth.unwrap_or(DEFAULT_BOUNDARY_LAYER_GROWTH);
        let value_error = |message: String, diagnostics: &mut Vec<FeaDiagnostic>| {
            coded(
                declaration,
                statement.span,
                "fea.semantic.mesh.boundary_layer",
                message,
                diagnostics,
            )
        };
        if !first_height.is_finite() || first_height <= 0.0 {
            value_error(
                format!("boundary_layer `{name}` first_height must be positive"),
                diagnostics,
            );
            continue;
        }
        if global_size_m.is_some_and(|global| first_height >= global) {
            value_error(
                format!(
                    "boundary_layer `{name}` first_height must be smaller than the mesh target_size"
                ),
                diagnostics,
            );
            continue;
        }
        if !(1.0..=runmat_meshing_core::MAXIMUM_WALL_LAYER_GROWTH).contains(&growth) {
            value_error(
                format!("boundary_layer `{name}` growth must be from 1 to 2"),
                diagnostics,
            );
            continue;
        }
        let Some(layers) = u32::try_from(layers)
            .ok()
            .filter(|layers| (1..=runmat_meshing_core::MAXIMUM_WALL_LAYERS).contains(layers))
        else {
            value_error(
                format!("boundary_layer `{name}` layers must be an integer from 1 to 64"),
                diagnostics,
            );
            continue;
        };
        if let Some(previous) = regions.insert(region_id.clone(), name.to_string()) {
            coded(
                declaration,
                statement.span,
                "fea.semantic.mesh.control_conflict",
                format!(
                    "boundary_layer `{name}` and boundary_layer `{previous}` both control region `{region_id}`"
                ),
                diagnostics,
            );
            continue;
        }
        if controls.contains_key(name) {
            coded(
                declaration,
                statement.span,
                "fea.semantic.mesh.control_conflict",
                format!("duplicate boundary_layer `{name}`"),
                diagnostics,
            );
            continue;
        }
        controls.insert(
            name.to_string(),
            MeshBoundaryLayerControl {
                control_id: name.to_string(),
                region_id,
                first_height_m: first_height,
                growth,
                layers,
            },
        );
    }
    controls.into_values().collect()
}
