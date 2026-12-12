//! `simulate.fluid-volume`: the cavity the picked solids enclose, closed by the picked caps, as
//! a `fluid_volume` feature, with what a study needs to read it by name:
//!
//! - `feature <name> = fluid_volume(bodies = […], caps = […], ports = […], seed = point(…))`;
//! - `output <name> = { body = feature.<name>.body }`, so the fluid body travels under its own
//!   product name (`select name "coolant"`). A part with no other output then exports only the
//!   fluid;
//! - with **Name ports and walls** (on by default), one face region per port
//!   (`region port_A : face = { select = [feature.<name>.face.port(port_A)], expect = exactly_one,
//!   body = feature.<name>.body }`) and one for the wetted walls (`select =
//!   [feature.<name>.face.wetted]`, `expect = one_or_more`), each limited to the fluid body.
//!
//! The names live in the part's own source, as every region's do. The new part is regenerated
//! at once: a fluid volume the kernel refuses (a leak, several cavities, a cap that closes no
//! opening) is refused with the kernel's message and nothing is written; one it builds is
//! written and its volume reported. A kernel that has no fluid volume (the grid test kernel)
//! writes the feature unchecked.

use super::simulate::valid_name;
use super::{fresh_id, model};
use crate::features::picks_of;
use crate::picks::Picks;
use crate::runtime::Files;
use runmat_cad::diagnostics::{DiagCode, Subject};
use runmat_cad::evaluate::{AnalysisRequest, AnalysisResult};
use runmat_cad::ids::{PartName, RegionName};
use runmat_cad::model::datum::PointRef;
use runmat_cad::model::fluid::FluidVolume;
use runmat_cad::model::items::{Cardinality, PartOutput, Region};
use runmat_cad::model::{Feature, FeatureKind};
use runmat_cad::refs::name::{Role, SourceTag};
use runmat_cad::refs::{Reference, TopoKind};
use runmat_cad::syntax::edit::{edit_part, EditFailure, SourceChange};
use runmat_cad::value::ValueExpr;
use serde_json::{Map, Value};

fn text<'a>(values: &'a Map<String, Value>, key: &str) -> &'a str {
    values
        .get(key)
        .and_then(Value::as_str)
        .map(str::trim)
        .unwrap_or("")
}

fn flag(values: &Map<String, Value>, key: &str, default: bool) -> bool {
    match values.get(key) {
        Some(Value::Bool(b)) => *b,
        Some(Value::String(s)) => s == "true",
        _ => default,
    }
}

/// The picks of `field` as body references.
fn bodies(
    values: &Map<String, Value>,
    field: &str,
    picks: &Picks,
) -> Result<Vec<Reference>, EditFailure> {
    picks_of(values, field)
        .iter()
        .map(|id| {
            let reference: Reference = serde_json::from_value(picks.reference(id)?)
                .map_err(|e| model(format!("`{id}`: {e}")))?;
            match reference.kind() {
                Some(TopoKind::Body) | None => Ok(reference),
                Some(other) => Err(model(format!("`{id}` is a {other}; pick bodies"))),
            }
        })
        .collect()
}

/// `x, y, z` in millimetres (each may end in `mm`).
fn seed(text: &str) -> Result<Option<PointRef>, EditFailure> {
    if text.is_empty() {
        return Ok(None);
    }
    let coords: Vec<f64> = text
        .split(',')
        .map(|c| {
            let c = c.trim();
            c.strip_suffix("mm")
                .unwrap_or(c)
                .trim()
                .parse::<f64>()
                .map_err(|_| model(format!("the seed point `{text}` isn't `x, y, z` in mm")))
        })
        .collect::<Result<_, _>>()?;
    let [x, y, z] = coords.as_slice() else {
        return Err(model(format!(
            "the seed point `{text}` isn't `x, y, z` in mm"
        )));
    };
    Ok(Some(PointRef::Coords {
        x: ValueExpr::mm(*x),
        y: ValueExpr::mm(*y),
        z: ValueExpr::mm(*z),
    }))
}

pub fn fluid_volume(
    path: &str,
    text_in: &str,
    files: &Files,
    values: &Map<String, Value>,
    picks: &Picks,
) -> Result<(SourceChange, String), EditFailure> {
    let solids = bodies(values, "bodies", picks)?;
    if solids.is_empty() {
        return Err(model("pick the solids around the cavity"));
    }
    let caps = bodies(values, "caps", picks)?;
    let ports: Vec<String> = text(values, "ports")
        .split(',')
        .map(str::trim)
        .filter(|p| !p.is_empty())
        .map(str::to_owned)
        .collect();
    if ports.len() > caps.len() {
        return Err(model(format!(
            "{} port names for {} caps: give one name per cap",
            ports.len(),
            caps.len()
        )));
    }
    for port in &ports {
        if !valid_name(port) {
            return Err(model(format!(
                "`{port}` isn't a port name: use letters, digits and `_`, starting with a letter"
            )));
        }
    }
    let feature = FluidVolume {
        bodies: solids,
        caps,
        ports,
        seed: seed(text(values, "seed"))?,
        keep_bodies: flag(values, "keep_bodies", true),
    };
    let regions = flag(values, "regions", true);
    let walls = match text(values, "walls") {
        "" => "wetted_walls",
        w => w,
    };
    if regions && !valid_name(walls) {
        return Err(model(format!(
            "`{walls}` isn't a region name: use letters, digits and `_`, starting with a letter"
        )));
    }
    let asked = text(values, "name");
    if !asked.is_empty() && !valid_name(asked) {
        return Err(model(format!(
            "`{asked}` isn't a name: use letters, digits and `_`, starting with a letter"
        )));
    }
    let port_names = feature.port_names();
    let mut id = String::new();
    let change = edit_part(text_in, path, |document| {
        id = if asked.is_empty() {
            fresh_id(document, "coolant")
        } else {
            asked.to_owned()
        };
        if document.features.iter().any(|f| f.id.0 == id) {
            return Err(model(format!(
                "the part already has a `{id}`; pick another name"
            )));
        }
        document
            .features
            .push(Feature::new(&id, FeatureKind::FluidVolume(feature.clone())));
        if !document.parts.iter().any(|o| o.name.as_str() == id) {
            document.parts.push(PartOutput {
                name: PartName::new(&id),
                body: Reference::feature_body(&id),
                part_number: None,
                material: None,
                color: None,
                properties: Vec::new(),
                label: None,
            });
        }
        if regions {
            let body = Reference::feature_body(&id);
            let mut add = |name: &str, select: Reference, expect: Cardinality| {
                if document.regions.iter().any(|r| r.name.as_str() == name) {
                    return Err(model(format!(
                        "the part already has a region `{name}`; give other port or wall names"
                    )));
                }
                document.regions.push(Region {
                    name: RegionName::new(name),
                    kind: TopoKind::Face,
                    select: vec![select],
                    expect,
                    label: None,
                    body: Some(body.clone()),
                });
                Ok(())
            };
            for port in &port_names {
                add(
                    port,
                    Reference::gen_face(&id, Role::FluidPort, SourceTag::Key { key: port.clone() }),
                    Cardinality::ExactlyOne,
                )?;
            }
            add(
                walls,
                Reference::gen_face(&id, Role::FluidWall, SourceTag::None),
                Cardinality::OneOrMore,
            )?;
        }
        Ok(())
    })?;
    let volume = built_volume(path, &change.source, files, &id)?;
    let ports = if port_names.is_empty() {
        "no ports".to_owned()
    } else {
        format!("ports {}", port_names.join(", "))
    };
    let summary = match volume {
        Some(v) => format!("Fluid volume {id}: {:.3} cm³, {ports}", v * 1e6),
        None => format!("Added fluid volume {id} ({ports})"),
    };
    Ok((change, summary))
}

/// The fluid volume's volume (m³) in the regenerated part; an error with the kernel's message
/// when the feature fails, `None` when the kernel has no fluid volume.
fn built_volume(
    path: &str,
    text: &str,
    files: &Files,
    id: &str,
) -> Result<Option<f64>, EditFailure> {
    let part = crate::runtime::regenerate_part_configured_in_files(path, text, files, None)
        .map_err(|d| model(d.first().map(|d| d.message.clone()).unwrap_or_default()))?;
    let mine = |s: &Subject| matches!(s, Subject::Feature { feature } if feature.0 == id);
    if let Some(error) = part
        .result
        .diagnostics
        .errors()
        .find(|d| mine(&d.site.subject))
    {
        if error.code == DiagCode::KernelNotSupported {
            return Ok(None);
        }
        return Err(model(error.message.clone()));
    }
    let display =
        runmat_cad::display::part_display(&part.result, part.kernel.as_ref(), &Default::default());
    let reference = format!("feature.{id}.body");
    let handles: Vec<_> = display
        .bodies
        .iter()
        .filter(|b| b.reference.as_deref() == Some(reference.as_str()))
        .filter_map(|b| part.result.state.bodies.get(b.index as usize))
        .map(|s| &s.handle)
        .collect();
    if handles.is_empty() {
        return Ok(None);
    }
    match part
        .kernel
        .analyze(&AnalysisRequest::MassProperties { density: 1.0 }, &handles)
    {
        Ok(AnalysisResult::MassProperties(m)) => Ok(Some(m.volume)),
        _ => Ok(None),
    }
}

#[cfg(test)]
mod tests {
    use crate::edit::edit_json;
    use crate::runtime::Files;
    use serde_json::{json, Value};

    const PART: &str = "part p {\n    sketch s on origin.xy {\n        l1 = line(start = [0 mm, 0 mm], end = [20 mm, 0 mm])\n        l2 = line(start = [20 mm, 0 mm], end = [20 mm, 10 mm])\n        l3 = line(start = [20 mm, 10 mm], end = [0 mm, 10 mm])\n        l4 = line(start = [0 mm, 10 mm], end = [0 mm, 0 mm])\n    }\n    feature block = extrude(profile = sketch.s, distance = 10 mm)\n    feature top = plane.offset(base = origin.xy, distance = 10 mm)\n    sketch c1 on plane.top {\n        k1 = line(start = [2 mm, 2 mm], end = [4 mm, 2 mm])\n        k2 = line(start = [4 mm, 2 mm], end = [4 mm, 4 mm])\n        k3 = line(start = [4 mm, 4 mm], end = [2 mm, 4 mm])\n        k4 = line(start = [2 mm, 4 mm], end = [2 mm, 2 mm])\n    }\n    feature cap_a = surface.planar(profile = sketch.c1)\n}\n";

    fn run(values: Value) -> Value {
        let request = json!({ "command": "simulate.fluid-volume", "values": values });
        serde_json::from_str(&edit_json(
            "/p/p.part",
            PART,
            &Files::new(),
            &request.to_string(),
        ))
        .unwrap()
    }

    /// On the grid test kernel the feature is written unchecked, with its output and regions.
    #[test]
    fn the_command_writes_the_feature_its_output_and_its_regions() {
        let out = run(json!({
            "name": "coolant",
            "bodies": ["feature.block.body"],
            "caps": ["feature.cap_a.body"],
            "ports": "inlet",
            "seed": "10, 5 mm, 5",
        }));
        assert_eq!(out["ok"], true, "{out}");
        let text = out["files"][0]["text"].as_str().unwrap();
        for line in [
            "    feature coolant = fluid_volume(",
            "bodies = [feature.block.body]",
            "caps = [feature.cap_a.body]",
            "ports = [inlet]",
            "seed = point(10 mm, 5 mm, 5 mm)",
            "    output coolant = { body = feature.coolant.body }",
            "    region inlet : face = {",
            "select = [feature.coolant.face.port(inlet)]",
            "expect = exactly_one",
            "body = feature.coolant.body",
            "    region wetted_walls : face = {",
            "select = [feature.coolant.face.wetted]",
        ] {
            assert!(text.contains(line), "missing `{line}` in\n{text}");
        }
        assert!(
            out["summary"].as_str().unwrap().contains("coolant"),
            "{out}"
        );
    }

    #[test]
    fn the_command_refuses_what_the_part_cannot_name() {
        let refused = |values: Value, says: &str| {
            let out = run(values);
            assert_eq!(out["ok"], false, "{out}");
            assert!(out["message"].as_str().unwrap().contains(says), "{out}");
        };
        refused(json!({ "caps": ["feature.cap_a.body"] }), "pick the solids");
        refused(
            json!({ "bodies": ["feature.block.body"], "caps": ["feature.cap_a.body"], "ports": "a, b" }),
            "2 port names for 1 caps",
        );
        refused(
            json!({ "bodies": ["feature.block.body"], "caps": ["feature.cap_a.body"], "seed": "1, 2" }),
            "isn't `x, y, z` in mm",
        );
        refused(
            json!({ "bodies": ["feature.block.body"], "caps": ["feature.cap_a.body"], "walls": "wet walls" }),
            "`wet walls` isn't a region name",
        );
    }
}
