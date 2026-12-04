//! Canvas and Outline picks as the model values command fields take.
//!
//! A pick arrives as the text the Desktop holds for it:
//!
//! - a face, edge or vertex the canvas picked: its reference text
//!   (`feature.body.face.end`, `edges_between(…, …)`, `vertex_of(…)`);
//! - an Outline node: `feature:<id>`, `sketch:<id>`, `body:<index>`, `origin:top|front|right|point`;
//! - a sketch entity in the sketch canvas: `sketch.<sketch>.<entity>`.
//!
//! Each is lowered through the part grammar's own value forms ([`CadValues`]), so a pick becomes
//! exactly the model value its source text would.

use crate::runtime::compile_part;
use runmat_cad::model::{FeatureKind, PartDocument, SketchGeometry};
use runmat_cad::syntax::edit::EditFailure;
use runmat_cad::syntax::value::CadValues;
use runmat_language::ast::Statement;
use runmat_language::json::ValueSyntax;
use runmat_language::{parse_source, Dialect};
use serde_json::{json, Value};
use std::cell::OnceCell;

/// The plane forms a plane field takes, with an example, for messages that ask for a plane.
pub const PLANE_PICK_FORMS: &str = "A plane field takes an origin plane (`origin.xy`, `origin.yz` or `origin.zx`; \
the Outline's `origin:top`, `origin:right` or `origin:front`), a datum plane (`plane.<name>` or `feature:<name>`) \
or a planar face (`feature.<name>.face.<face>`, such as `feature.body.face.end`). \
Example: `{\"command\": \"part.sketch\", \"values\": {\"plane\": \"origin.xy\"}}`.";

fn model(message: impl Into<String>) -> EditFailure {
    EditFailure::Model(message.into())
}

/// One expression's model value, as the part grammar lowers it.
pub fn lower_text(text: &str) -> Result<Value, EditFailure> {
    let source = format!("part probe {{\n    let probe = {text}\n}}\n");
    let syntax = parse_source(Dialect::Part, source);
    if !syntax.diagnostics.is_empty() {
        return Err(model(format!("`{text}` isn't a reference")));
    }
    let expr = syntax
        .syntax()
        .descendants()
        .into_iter()
        .filter_map(Statement::cast)
        .find_map(|s| match s {
            Statement::Value(v) if v.keyword() == "let" => v.value(),
            _ => None,
        })
        .ok_or_else(|| model(format!("`{text}` isn't a reference")))?;
    match CadValues.lower(&expr) {
        Some(Ok(json)) => Ok(json.to_value()),
        Some(Err(e)) => Err(model(format!("`{text}`: {}", e.message))),
        None => Err(model(format!("`{text}` isn't a reference"))),
    }
}

/// What a lowered reference names: `edge`, `vertex` or `face`.
pub fn topo(reference: &Value) -> &'static str {
    match reference["ref"].as_str() {
        Some("edges_between") => "edge",
        Some("vertex_of") => "vertex",
        Some("piece") => topo(&reference["base"]),
        _ if reference["kind"] == "edge" => "edge",
        _ if reference["kind"] == "vertex" => "vertex",
        _ if reference["kind"] == "body" => "body",
        _ => "face",
    }
}

/// "a face", "an edge": a topology kind with its article, for messages.
pub fn a_kind(kind: &str) -> String {
    match kind {
        "edge" => "an edge".to_owned(),
        other => format!("a {other}"),
    }
}

/// What a part's picks resolve against: its document, and (when a pick names a body by its
/// index) its display.
pub struct Picks<'a> {
    pub document: &'a PartDocument,
    path: &'a str,
    pub(crate) text: &'a str,
    display: OnceCell<Value>,
}

impl<'a> Picks<'a> {
    pub fn new(document: &'a PartDocument, path: &'a str, text: &'a str) -> Self {
        Self {
            document,
            path,
            text,
            display: OnceCell::new(),
        }
    }

    /// The regenerated part's display (`Null` when it doesn't regenerate).
    fn display(&self) -> &Value {
        self.display.get_or_init(|| {
            compile_part(self.path, self.text)
                .ok()
                .and_then(|c| serde_json::to_value(&c.display).ok())
                .unwrap_or_default()
        })
    }

    /// The regenerated part's display bodies (faces with their reference texts).
    pub fn bodies(&self) -> &[Value] {
        self.display()["bodies"]
            .as_array()
            .map(Vec::as_slice)
            .unwrap_or_default()
    }

    /// Sketch `id` as the regenerated part draws it, solved (points in metres).
    pub(crate) fn sketch_display(&self, id: &str) -> Option<&Value> {
        self.display()["sketches"]
            .as_array()?
            .iter()
            .find(|s| s["id"].as_str() == Some(id))
    }

    /// Sketch `id`'s plane as the regenerated part draws it.
    pub(crate) fn sketch_frame(
        &self,
        id: &str,
    ) -> Option<crate::edit::sketch::placed::SketchFrame> {
        crate::edit::sketch::placed::SketchFrame::of_display(self.display(), id)
    }

    /// The model point (metres) of a vertex pick: its reference text (`vertex_of(…)`), as the
    /// regenerated part's display bodies carry it.
    pub(crate) fn vertex_point(&self, pick: &str) -> Option<[f64; 3]> {
        self.bodies()
            .iter()
            .filter_map(|b| b["vertices"].as_array())
            .flatten()
            .find(|v| v["reference"].as_str() == Some(pick))
            .and_then(|v| {
                let p = v["point"].as_array()?;
                Some([
                    p.first()?.as_f64()?,
                    p.get(1)?.as_f64()?,
                    p.get(2)?.as_f64()?,
                ])
            })
    }

    fn kind_of(&self, feature: &str) -> Option<&'static str> {
        let f = self.document.features.iter().find(|f| f.id.0 == feature)?;
        Some(match &f.kind {
            FeatureKind::Sketch(_) => "sketch",
            FeatureKind::Plane(_) => "plane",
            FeatureKind::Axis(_) => "axis",
            FeatureKind::Point(_) => "point",
            FeatureKind::Frame(_) => "frame",
            _ => "feature",
        })
    }

    /// A pick's source text.
    fn text_of(&self, pick: &str) -> Result<String, EditFailure> {
        if let Some(which) = pick.strip_prefix("origin:") {
            return Ok(match which {
                "top" => "origin.xy",
                "front" => "origin.zx",
                "right" => "origin.yz",
                "point" => "origin.point",
                "x" | "y" | "z" => return Ok(format!("origin.{which}")),
                other => return Err(model(format!("`origin:{other}` isn't a datum"))),
            }
            .to_owned());
        }
        if let Some(at) = pick.strip_prefix("body:") {
            let i: usize = at
                .parse()
                .map_err(|_| model(format!("`{pick}` isn't a body")))?;
            return self
                .bodies()
                .iter()
                .find(|b| b["index"].as_u64() == Some(i as u64))
                .and_then(|b| b["reference"].as_str())
                .map(str::to_owned)
                .ok_or_else(|| model(format!("body {i} has no name to refer to")));
        }
        if let Some(id) = pick
            .strip_prefix("feature:")
            .or_else(|| pick.strip_prefix("sketch:"))
        {
            return Ok(match self.kind_of(id) {
                Some("plane") => format!("plane.{id}"),
                Some("axis") => format!("axis.{id}"),
                Some("point") => format!("point.{id}"),
                Some("sketch") => format!("sketch.{id}"),
                _ => format!("feature.{id}.body"),
            });
        }
        Ok(pick.to_owned())
    }

    /// A face, edge, vertex or body reference.
    pub fn reference(&self, pick: &str) -> Result<Value, EditFailure> {
        let v = lower_text(&self.text_of(pick)?)?;
        if v.get("ref").is_some() {
            return Ok(v);
        }
        Err(model(format!(
            "`{pick}` isn't a face, edge, vertex or body"
        )))
    }

    pub fn references(&self, picks: &[String]) -> Result<Vec<Value>, EditFailure> {
        picks.iter().map(|p| self.reference(p)).collect()
    }

    /// A reference of one of `kinds` (`face`, `edge`, `vertex`, `body`): any other kind is
    /// refused before the edit is written, with `what` naming what the field wants.
    pub fn reference_of(
        &self,
        pick: &str,
        kinds: &[&str],
        what: &str,
    ) -> Result<Value, EditFailure> {
        let v = self.reference(pick)?;
        let kind = topo(&v);
        if kinds.contains(&kind) {
            Ok(v)
        } else {
            Err(model(format!("`{pick}` is {}; pick {what}", a_kind(kind))))
        }
    }

    /// A plane: a datum plane, or a planar face.
    pub fn plane(&self, pick: &str) -> Result<Value, EditFailure> {
        let not_a_plane = || {
            model(format!(
                "`{pick}` isn't a plane or a face. {PLANE_PICK_FORMS}"
            ))
        };
        let v = lower_text(&self.text_of(pick)?).map_err(|_| not_a_plane())?;
        if v.get("on").is_some() {
            return Ok(v);
        }
        if v.get("ref").is_some() {
            if matches!(topo(&v), "edge" | "vertex") {
                return Err(not_a_plane());
            }
            return Ok(json!({ "on": "face", "face": v }));
        }
        Err(not_a_plane())
    }

    /// A sketch plane: [`Picks::plane`], refused at the pick when it is a face whose surface
    /// the regenerated part knows and that surface is not a plane. The rebuild would refuse it
    /// the same way (`cad.ref.kind_mismatch`), so the edit is never written.
    pub fn sketch_plane(&self, pick: &str) -> Result<Value, EditFailure> {
        let plane = self.plane(pick)?;
        if plane["on"] == "face" {
            if let Some(surface) = self.face_surface(&self.text_of(pick)?) {
                if surface["surface"] != "plane" {
                    return Err(model(format!(
                        "cad.ref.kind_mismatch: `{pick}` is not planar; pick a plane or a planar face to sketch on"
                    )));
                }
            }
        }
        Ok(plane)
    }

    /// The surface of the face named `face` (its reference text), as the regenerated part's
    /// display carries it; `None` when the face isn't drawn or its surface isn't known.
    fn face_surface(&self, face: &str) -> Option<&Value> {
        self.bodies()
            .iter()
            .filter_map(|b| b["faces"].as_array())
            .flatten()
            .find(|f| {
                f["reference"] == face
                    || f["names"]
                        .as_array()
                        .is_some_and(|n| n.iter().any(|n| n == face))
            })
            .map(|f| &f["surface"])
            .filter(|surface| !surface.is_null())
    }

    /// An axis: a datum axis, a straight or circular edge, a cylindrical or conical face, or a
    /// sketch line (`sketch.<sketch>.<line>`, such as a construction centerline).
    pub fn axis(&self, pick: &str) -> Result<Value, EditFailure> {
        if let Some((sketch, entity)) = pick
            .strip_prefix("sketch.")
            .and_then(|rest| rest.split_once('.'))
            .filter(|(s, e)| !e.contains('.') && self.kind_of(s) == Some("sketch"))
        {
            return Ok(json!({ "along": "sketch_line", "sketch": sketch, "entity": entity }));
        }
        let v = lower_text(&self.text_of(pick)?)?;
        if v.get("along").is_some() {
            return Ok(v);
        }
        if v.get("ref").is_some() {
            return Ok(match topo(&v) {
                "edge" => json!({ "along": "edge", "edge": v }),
                "face" => json!({ "along": "face", "face": v }),
                other => return Err(model(format!("`{pick}` is a {other}, which gives no axis"))),
            });
        }
        Err(model(format!(
            "`{pick}` isn't an axis, an edge, a cylindrical face or a sketch line"
        )))
    }

    /// A direction: anything [`Self::axis`] takes (an edge or axis runs along itself), or a plane
    /// (a datum plane or the Outline's `origin:top`), which gives its normal. A planar face is
    /// an axis pick whose direction is its outward normal.
    pub fn direction(&self, pick: &str) -> Result<Value, EditFailure> {
        match self.axis(pick) {
            Ok(axis) => Ok(axis),
            Err(not_an_axis) => match lower_text(&self.text_of(pick)?) {
                Ok(v) if v.get("on").is_some() => Ok(json!({ "along": "normal", "plane": v })),
                _ => Err(match not_an_axis {
                    EditFailure::Model(_) => model(format!(
                        "`{pick}` gives no direction; pick a straight edge, an axis, a sketch line, \
                         a plane or a planar face (its normal)"
                    )),
                    other => other,
                }),
            },
        }
    }

    /// A point: a datum point, a vertex, or a sketch point (a point entity, an arc's or circle's
    /// centre, a line's start).
    pub fn point(&self, pick: &str) -> Result<Value, EditFailure> {
        if let Some(rest) = pick.strip_prefix("sketch.") {
            let parts: Vec<&str> = rest.split('.').collect();
            if parts.len() == 2 {
                let role = self.point_role(parts[0], parts[1]);
                return lower_text(&format!("sketch.{}.{}.{role}", parts[0], parts[1]));
            }
        }
        let v = lower_text(&self.text_of(pick)?)?;
        if v.get("point").is_some() {
            return Ok(v);
        }
        if v.get("ref").is_some() && topo(&v) == "vertex" {
            return Ok(json!({ "point": "vertex", "vertex": v }));
        }
        Err(model(format!("`{pick}` isn't a point or a vertex")))
    }

    fn point_role(&self, sketch: &str, entity: &str) -> &'static str {
        let kind = self
            .document
            .features
            .iter()
            .find(|f| f.id.0 == sketch)
            .and_then(|f| serde_json::to_value(&f.kind).ok())
            .and_then(|k| {
                k["entities"].as_array().and_then(|es| {
                    es.iter()
                        .find(|e| e["id"] == entity)
                        .and_then(|e| e["geometry"]["entity"].as_str().map(str::to_owned))
                })
            });
        match kind.as_deref() {
            Some("point") => "at",
            Some("circle") | Some("arc") => "center",
            _ => "start",
        }
    }

    /// The sketch a profile pick names.
    pub fn sketch(&self, pick: &str) -> Result<String, EditFailure> {
        let id = pick
            .strip_prefix("feature:")
            .or_else(|| pick.strip_prefix("sketch:"))
            .or_else(|| pick.strip_prefix("sketch."))
            .map(|s| s.split('.').next().unwrap_or(s))
            .ok_or_else(|| model(format!("`{pick}` isn't a sketch")))?;
        match self.kind_of(id) {
            Some("sketch") => Ok(id.to_owned()),
            _ => Err(model(format!("`{id}` isn't a sketch"))),
        }
    }

    /// A sketch entity pick (`sketch.s1.l1`) as (sketch, entity). A whole sketch (`feature:s1`)
    /// stands for its one line when it draws exactly one (a bend line's sketch).
    pub fn sketch_entity(&self, pick: &str) -> Result<(String, String), EditFailure> {
        if let Some(id) = pick
            .strip_prefix("feature:")
            .or_else(|| pick.strip_prefix("sketch:"))
        {
            let lines: Vec<&str> = self
                .document
                .features
                .iter()
                .find(|f| f.id.0 == id)
                .and_then(|f| match &f.kind {
                    FeatureKind::Sketch(sketch) => Some(sketch),
                    _ => None,
                })
                .map(|sketch| {
                    sketch
                        .entities
                        .iter()
                        .filter(|e| !e.construction)
                        .filter(|e| matches!(e.geometry, SketchGeometry::Line { .. }))
                        .map(|e| e.id.0.as_str())
                        .collect()
                })
                .ok_or_else(|| model(format!("`{pick}` isn't a sketch entity")))?;
            return match lines.as_slice() {
                [line] => Ok((id.to_owned(), (*line).to_owned())),
                _ => Err(model(format!(
                    "`{id}` draws {} lines: pick the one to use",
                    lines.len()
                ))),
            };
        }
        let rest = pick
            .strip_prefix("sketch.")
            .ok_or_else(|| model(format!("`{pick}` isn't a sketch entity")))?;
        let (s, e) = rest
            .split_once('.')
            .ok_or_else(|| model(format!("`{pick}` isn't a sketch entity")))?;
        Ok((s.to_owned(), e.to_owned()))
    }

    /// The body (reference) a face belongs to, from the display.
    pub fn body_of_face(&self, face: &str) -> Option<Value> {
        let body = self.bodies().iter().find(|b| {
            b["faces"].as_array().is_some_and(|fs| {
                fs.iter().any(|f| {
                    f["reference"] == face
                        || f["names"]
                            .as_array()
                            .is_some_and(|n| n.iter().any(|n| n == face))
                })
            })
        })?;
        lower_text(body["reference"].as_str()?).ok()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn picks_lower_to_the_values_their_text_writes() {
        let face = lower_text("feature.body.face.end").unwrap();
        assert_eq!(face["ref"], "name");
        let edge =
            lower_text("edges_between(feature.body.face.side(s1.l1), feature.body.face.end)")
                .unwrap();
        assert_eq!(edge["ref"], "edges_between");
        let plane = lower_text("origin.xy").unwrap();
        assert_eq!(plane["on"], "datum");
        assert!(lower_text("3 mm").is_err() || lower_text("3 mm").unwrap().get("ref").is_none());
    }

    #[test]
    fn a_sketch_with_one_line_stands_for_that_line() {
        let text = "part p {\n    sketch s1 on origin.xy {\n        b1 = line(start = [0 mm, 0 mm], end = [10 mm, 0 mm])\n    }\n    sketch s2 on origin.xy {\n        a = line(start = [0 mm, 0 mm], end = [10 mm, 0 mm])\n        b = line(start = [10 mm, 0 mm], end = [10 mm, 5 mm])\n    }\n}\n";
        let parsed = runmat_cad::syntax::parse_part("/p.part", text);
        let document = parsed.document.expect("parses");
        let picks = Picks::new(&document, "/p.part", text);
        assert_eq!(
            picks.sketch_entity("feature:s1").unwrap(),
            ("s1".to_owned(), "b1".to_owned())
        );
        assert_eq!(
            picks.sketch_entity("sketch.s2.b").unwrap(),
            ("s2".to_owned(), "b".to_owned())
        );
        assert!(picks.sketch_entity("feature:s2").is_err());
    }
}
