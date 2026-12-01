//! Edit on a drawing annotation that the drawn part's PMI backs: a GD&T frame, a datum, a datum
//! target, a surface finish or a toleranced dimension. The form reads the PMI item back from the
//! part (`form`). Confirm takes the item out of the part's PMI before the command declares it
//! again (`strip`), so the part and the drawing change together in one step.

use super::reopen::edge_pick;
use super::*;
use runmat_cad::drawing::{Annotation, AnnotationKind, DimensionStyle};
use runmat_cad::pmi::{Characteristic, MaterialCondition, PmiSet, Removal, TargetShape};
use runmat_cad::syntax::edit::edit_part;
use runmat_cad::syntax::parse_part;
use runmat_cad::units::length_mm as mm;
use runmat_cad::value::ValueExpr;
use serde_json::json;

/// The PMI item an annotation shows.
enum Item {
    Tolerance(String),
    Datum(String),
    Target(String, u32),
    Finish(Reference),
    /// A toleranced dimension: a size or a location, by name.
    Dimension(String),
}

fn item(annotation: &Annotation) -> Option<Item> {
    Some(match &annotation.kind {
        AnnotationKind::Gdt { tolerance } => Item::Tolerance(tolerance.clone()),
        AnnotationKind::DatumSymbol { label } => Item::Datum(label.clone()),
        AnnotationKind::DatumTarget { label } => {
            let split = label.find(|c: char| c.is_ascii_digit())?;
            let (datum, index) = label.split_at(split);
            Item::Target(datum.to_owned(), index.parse().ok()?)
        }
        AnnotationKind::SurfaceFinish { on } => Item::Finish(on.clone()),
        AnnotationKind::Dimension {
            pmi: Some(name), ..
        } => Item::Dimension(name.clone()),
        _ => return None,
    })
}

/// The part the annotation's view draws and its PMI.
fn pmi_of(d: &Drawing, view: &str) -> Result<(String, PmiSet), EditFailure> {
    let (file, text) = pmi::part_of(d, view)?;
    let part = parse_part(&file, text).document.ok_or_else(|| {
        model(format!(
            "{file} has errors; fix them before editing its PMI"
        ))
    })?;
    Ok((file, part.pmi))
}

fn cannot(what: &str) -> EditFailure {
    model(format!("Edit can't reopen {what}; change it in the part"))
}

/// The word `pmi::characteristic` reads for `c`.
fn characteristic_word(c: Characteristic) -> &'static str {
    match c {
        Characteristic::Straightness => "straightness",
        Characteristic::Flatness => "flatness",
        Characteristic::Circularity => "circularity",
        Characteristic::Cylindricity => "cylindricity",
        Characteristic::ProfileOfLine => "profile_of_line",
        Characteristic::ProfileOfSurface => "profile_of_surface",
        Characteristic::Parallelism => "parallelism",
        Characteristic::Perpendicularity => "perpendicularity",
        Characteristic::Angularity => "angularity",
        Characteristic::Position => "position",
        Characteristic::Concentricity => "concentricity",
        Characteristic::Symmetry => "symmetry",
        Characteristic::CircularRunout => "circular_runout",
        Characteristic::TotalRunout => "total_runout",
    }
}

fn condition_suffix(m: MaterialCondition) -> &'static str {
    match m {
        MaterialCondition::Mmc => "(M)",
        MaterialCondition::Lmc => "(L)",
        _ => "",
    }
}

/// The deviations of a toleranced value (mm): plus, minus.
fn deviations(value: &ValueExpr) -> Option<(f64, f64)> {
    match value {
        ValueExpr::Toleranced { plus, minus, .. } => Some((mm(plus)?, mm(minus)?)),
        _ => None,
    }
}

/// The command and values that declare `annotation`'s PMI item again, or None when no PMI item
/// backs it.
pub fn form(d: &Drawing, annotation: &Annotation) -> Option<Result<(String, Values), EditFailure>> {
    let item = item(annotation)?;
    Some((|| {
        let view = annotation.view.as_str();
        let (file, pmi) = pmi_of(d, view)?;
        let missing = |what: &str| model(format!("{file} declares no {what} any more"));
        let mut v = Values::new();
        let command = match item {
            Item::Tolerance(name) => {
                let t = pmi
                    .tolerances
                    .iter()
                    .find(|t| t.name == name)
                    .ok_or_else(|| missing(&format!("tolerance `{name}`")))?;
                let [on] = t.on.as_slice() else {
                    return Err(cannot("a tolerance on more than one face"));
                };
                if t.projected.is_some() {
                    return Err(cannot("a projected tolerance zone"));
                }
                let zone = mm(&t.tolerance).ok_or_else(|| cannot("a zone that isn't in mm"))?;
                let mut cells = vec![
                    characteristic_word(t.characteristic).to_owned(),
                    format!(
                        "{}{zone}{}",
                        if t.diametral { "⌀" } else { "" },
                        condition_suffix(t.modifier)
                    ),
                ];
                cells.extend(
                    t.datums
                        .iter()
                        .map(|r| format!("{}{}", r.label, condition_suffix(r.modifier))),
                );
                v.insert("frame".into(), json!(cells.join("|")));
                v.insert("attach".into(), json!([edge_pick(view, on)?]));
                "drawing.gdt"
            }
            Item::Datum(label) => {
                let datum = pmi
                    .datums
                    .iter()
                    .find(|x| x.label == label)
                    .ok_or_else(|| missing(&format!("datum {label}")))?;
                v.insert("label".into(), json!(label));
                v.insert("attach".into(), json!([edge_pick(view, &datum.on)?]));
                "drawing.datum"
            }
            Item::Target(datum, index) => {
                let t = pmi
                    .targets
                    .iter()
                    .find(|t| t.datum == datum && t.index == index)
                    .ok_or_else(|| missing(&format!("datum target {datum}{index}")))?;
                let (shape, size) = match &t.shape {
                    TargetShape::Point => ("point", None),
                    TargetShape::Line { length } => ("line", mm(length)),
                    TargetShape::Circle { diameter } => ("circle", mm(diameter)),
                    TargetShape::Rectangle { width, height } => {
                        if mm(width) != mm(height) {
                            return Err(cannot("a rectangular target that isn't square"));
                        }
                        ("rectangle", mm(width))
                    }
                };
                v.insert("label".into(), json!(format!("{datum}{index}")));
                v.insert("shape".into(), json!(shape));
                if let Some(size) = size {
                    v.insert("size".into(), json!(size));
                }
                v.insert("attach".into(), json!([edge_pick(view, &t.on)?]));
                "drawing.datum-target"
            }
            Item::Finish(on) => {
                let f = pmi
                    .finishes
                    .iter()
                    .find(|f| f.on.contains(&on))
                    .ok_or_else(|| missing("finish on that face"))?;
                if f.on.len() != 1
                    || f.process.is_some()
                    || f.lay.is_some()
                    || f.removal != Removal::Any
                {
                    return Err(cannot(
                        "a finish with a process, lay, removal or more than one face",
                    ));
                }
                let ra = mm(&f.ra).ok_or_else(|| cannot("an Ra that isn't a length"))?;
                // The form takes Ra in µm.
                let um = (ra * 1.0e6).round() / 1.0e3;
                v.insert("ra".into(), json!(um.to_string()));
                v.insert("attach".into(), json!([edge_pick(view, &on)?]));
                "drawing.surface-finish"
            }
            Item::Dimension(name) => {
                let AnnotationKind::Dimension {
                    style, references, ..
                } = &annotation.kind
                else {
                    return Err(cannot("this annotation"));
                };
                let measure = match style {
                    DimensionStyle::Linear => "linear",
                    DimensionStyle::Radius => "radius",
                    DimensionStyle::Diameter => "diameter",
                    _ => return Err(cannot("this dimension")),
                };
                let (value, fit) = if let Some(s) = pmi.sizes.iter().find(|s| s.name == name) {
                    (&s.size, s.fit.clone())
                } else if let Some(l) = pmi.locations.iter().find(|l| l.name == name) {
                    (&l.distance, None)
                } else {
                    return Err(missing(&format!("dimension `{name}`")));
                };
                match (fit, deviations(value)) {
                    (Some(fit), _) => {
                        v.insert("tolerance".into(), json!("fit"));
                        v.insert("fit".into(), json!(fit));
                    }
                    (None, Some((plus, minus))) => {
                        let symmetric = (plus - minus).abs() < 1.0e-12;
                        v.insert(
                            "tolerance".into(),
                            json!(if symmetric { "symmetric" } else { "bilateral" }),
                        );
                        v.insert("plus".into(), json!(plus));
                        if !symmetric {
                            v.insert("minus".into(), json!(minus));
                        }
                    }
                    (None, None) => {
                        v.insert("tolerance".into(), json!("none"));
                    }
                }
                let picks: Result<Vec<_>, _> =
                    references.iter().map(|r| edge_pick(view, r)).collect();
                v.insert("items".into(), json!(picks?));
                v.insert("measure".into(), json!(measure));
                "drawing.smart-dimension"
            }
        };
        Ok((command.to_owned(), v))
    })())
}

/// The part file and its text with `annotation`'s PMI item taken out, or None when no PMI item
/// backs it.
pub fn strip(
    d: &Drawing,
    annotation: &Annotation,
) -> Option<Result<(String, String), EditFailure>> {
    let item = item(annotation)?;
    Some((|| {
        let (file, text) = pmi::part_of(d, &annotation.view)?;
        let change = edit_part(text, &file, |part| {
            let pmi = &mut part.pmi;
            match &item {
                Item::Tolerance(name) => pmi.tolerances.retain(|t| &t.name != name),
                Item::Datum(label) => pmi.datums.retain(|x| &x.label != label),
                Item::Target(datum, index) => pmi
                    .targets
                    .retain(|t| !(&t.datum == datum && t.index == *index)),
                Item::Finish(on) => pmi.finishes.retain(|f| f.on != [on.clone()]),
                Item::Dimension(name) => {
                    pmi.sizes.retain(|s| &s.name != name);
                    pmi.locations.retain(|l| &l.name != name);
                }
            }
            Ok(())
        })?;
        Ok((file, change.source))
    })())
}

/// The part's change from its text as it stood to `written`, checked for datums the edit took
/// away from a tolerance or another of the drawing's datum symbols.
pub fn part_change(
    d: &Drawing,
    file: &str,
    written: &str,
    kept: &[&Annotation],
) -> Result<FileEdit, EditFailure> {
    let original = d
        .files
        .get(file)
        .ok_or_else(|| model(format!("{file} isn't in the workspace")))?;
    let pmi = parse_part(file, written)
        .document
        .ok_or_else(|| model(format!("{file} doesn't read back after the edit")))?
        .pmi;
    let declared = |label: &str| pmi.datums.iter().any(|x| x.label == label);
    for t in &pmi.tolerances {
        if let Some(r) = t.datums.iter().find(|r| !declared(&r.label)) {
            return Err(model(format!(
                "tolerance {} cites datum {}, which this edit takes away; change the tolerance first",
                t.name, r.label
            )));
        }
    }
    for a in kept {
        if let AnnotationKind::DatumSymbol { label } = &a.kind {
            if !declared(label) && pmi::part_of(d, &a.view).is_ok_and(|(f, _)| f == file) {
                return Err(model(format!(
                    "{} shows datum {label}, which this edit takes away",
                    a.id
                )));
            }
        }
    }
    let change = edit_part(original, file, |part| {
        part.pmi = pmi;
        Ok(())
    })?;
    Ok((file.to_owned(), original.clone(), change))
}
