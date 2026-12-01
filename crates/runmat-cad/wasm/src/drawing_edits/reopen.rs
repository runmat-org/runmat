//! Edit on a drawing's annotations and tables: the command that made the item reopens with the
//! values that make it again (`item_form`), and Confirm replaces the item in place (`replace`).
//! A tolerance, datum, finish or frame lives in the drawn part's PMI: its form reads the PMI item
//! back and Confirm declares it again in the part (`reopen_pmi`). A level, grid or door swing has
//! no command here: those have no form to reopen (the caller shows Properties).

use super::*;
use crate::feature_form::Form;
use runmat_cad::drawing::{AnnotationKind, DimensionStyle, TableKind};
use runmat_cad::syntax::refs::print_reference;
use runmat_cad::value::ValueExpr;
use serde_json::json;

pub(super) fn edge_pick(view: &str, reference: &Reference) -> Result<String, EditFailure> {
    let text = print_reference(reference).ok_or_else(|| model("a reference with no text form"))?;
    Ok(format!("edge:{view}|{text}"))
}

pub(super) fn mm(value: &ValueExpr) -> Option<f64> {
    match value {
        ValueExpr::Quantity { value, unit } if unit == "mm" => Some(*value),
        ValueExpr::Number { value } => Some(*value),
        _ => None,
    }
}

fn point_pick(at: [f64; 2]) -> Option<Value> {
    (at != [0.0, 0.0]).then(|| json!([format!("point:{},{}", at[0], at[1])]))
}

fn cannot(what: &str) -> EditFailure {
    model(format!("Edit can't reopen {what}; change it in Properties"))
}

fn annotation_form(d: &Drawing, id: &str) -> Result<Form, EditFailure> {
    let annotation = d
        .document
        .annotations
        .iter()
        .find(|a| a.id == id)
        .ok_or_else(|| model(format!("the drawing has no annotation `{id}`")))?;
    let view = annotation.view.as_str();
    let mut v = Values::new();
    if let Some(form) = super::reopen_pmi::form(d, annotation) {
        let (command, mut values) = form?;
        if let Some(at) = point_pick(annotation.at) {
            values.insert("at".into(), at);
        }
        return Ok(Form { command, values });
    }
    let command = match &annotation.kind {
        AnnotationKind::Note {
            text,
            leader,
            width,
        } => {
            v.insert("text".into(), json!(text));
            if let Some(leader) = leader {
                v.insert("attach".into(), json!([edge_pick(view, leader)?]));
            }
            if let Some(w) = width.as_ref().and_then(mm) {
                v.insert("width".into(), json!(w));
            }
            "drawing.note"
        }
        AnnotationKind::Balloon { occurrence, .. } => {
            v.insert(
                "attach".into(),
                json!([format!("edge:{view}|occurrence:{occurrence}")]),
            );
            "drawing.balloon"
        }
        AnnotationKind::CenterMark { on } => {
            v.insert("edges".into(), json!([edge_pick(view, on)?]));
            "drawing.center-mark"
        }
        AnnotationKind::Centerline { between } => {
            let picks: Result<Vec<_>, _> = between.iter().map(|r| edge_pick(view, r)).collect();
            v.insert("edges".into(), json!(picks?));
            "drawing.centerline"
        }
        AnnotationKind::HoleCallout { hole } => {
            v.insert("hole".into(), json!([edge_pick(view, hole)?]));
            "drawing.hole-callout"
        }
        AnnotationKind::Weld {
            on,
            symbol,
            size,
            all_around,
            field,
            ..
        } => {
            v.insert("attach".into(), json!([edge_pick(view, on)?]));
            v.insert("type".into(), json!(symbol));
            if let Some(s) = size.as_ref().and_then(mm) {
                v.insert("size".into(), json!(s));
            }
            v.insert("all_around".into(), json!(all_around));
            v.insert("field".into(), json!(field));
            "drawing.weld-symbol"
        }
        AnnotationKind::Dimension {
            style,
            references,
            pmi: None,
            group: None,
            reference: false,
            ..
        } => {
            let picks = references
                .iter()
                .map(|r| edge_pick(view, r))
                .collect::<Result<Vec<_>, _>>()?;
            let measure = match style {
                DimensionStyle::Linear => "linear",
                DimensionStyle::Angular => "angular",
                DimensionStyle::Radius => "radius",
                DimensionStyle::Diameter => "diameter",
                // An ordinate dimension measures one feature from the zero edge; a baseline
                // measures each feature from its first edge; a chain runs across its edges.
                DimensionStyle::Ordinate | DimensionStyle::Baseline => {
                    let [zero, items @ ..] = picks.as_slice() else {
                        return Err(cannot("this dimension"));
                    };
                    let (field, command) = if *style == DimensionStyle::Ordinate {
                        ("origin", "drawing.ordinate")
                    } else {
                        ("base", "drawing.baseline")
                    };
                    v.insert(field.into(), json!([zero]));
                    v.insert("items".into(), json!(items));
                    if let Some(at) = point_pick(annotation.at) {
                        v.insert("at".into(), at);
                    }
                    return Ok(Form {
                        command: command.into(),
                        values: v,
                    });
                }
                DimensionStyle::Chain => {
                    v.insert("items".into(), json!(picks));
                    if let Some(at) = point_pick(annotation.at) {
                        v.insert("at".into(), at);
                    }
                    return Ok(Form {
                        command: "drawing.chain".into(),
                        values: v,
                    });
                }
                _ => return Err(cannot("this dimension")),
            };
            v.insert("items".into(), json!(picks));
            v.insert("measure".into(), json!(measure));
            "drawing.smart-dimension"
        }
        _ => return Err(cannot("this annotation")),
    };
    if let Some(at) = point_pick(annotation.at) {
        v.insert("at".into(), at);
    }
    Ok(Form {
        command: command.into(),
        values: v,
    })
}

/// A revision or notes table reopens on its newest row: Edit changes that one.
fn table_form(d: &Drawing, name: &str) -> Result<Form, EditFailure> {
    let table = d
        .document
        .tables
        .iter()
        .find(|t| t.name == name)
        .ok_or_else(|| model(format!("the drawing has no table `{name}`")))?;
    let mut v = Values::new();
    let command = match &table.kind {
        TableKind::Bom {
            view,
            include_fasteners,
            spec,
        } => {
            v.insert("view".into(), json!([format!("view:{view}")]));
            v.insert("fasteners".into(), json!(include_fasteners));
            let kind = match spec.structure {
                runmat_cad::drawing::bom_table::BomStructure::TopLevel => "top",
                runmat_cad::drawing::bom_table::BomStructure::PartsOnly => "parts",
                runmat_cad::drawing::bom_table::BomStructure::Indented => "indented",
            };
            v.insert("type".into(), json!(kind));
            "table.bom"
        }
        TableKind::CutList { view } => {
            v.insert("view".into(), json!([format!("view:{view}")]));
            "table.cut-list"
        }
        TableKind::Bend { view } => {
            v.insert("view".into(), json!([format!("view:{view}")]));
            "table.bend"
        }
        TableKind::Hole { view, origin, spec } => {
            v.insert("origin".into(), json!([edge_pick(view, origin)?]));
            v.insert(
                "combine".into(),
                json!(spec.tagging == runmat_cad::drawing::hole_table::HoleTagging::BySize),
            );
            "table.hole"
        }
        TableKind::Revision { rows } => {
            let row = rows
                .last()
                .ok_or_else(|| cannot("an empty revision table"))?;
            v.insert("rev".into(), json!(row.rev));
            v.insert("description".into(), json!(row.description));
            v.insert("date".into(), json!(row.date));
            v.insert("by".into(), json!(row.by));
            "table.revision"
        }
        TableKind::Notes { rows, .. } => {
            let row = rows.last().ok_or_else(|| cannot("an empty notes table"))?;
            v.insert("text".into(), json!(row));
            "table.notes"
        }
        _ => return Err(cannot("this table")),
    };
    if let Some(at) = table.at.and_then(point_pick) {
        v.insert("at".into(), at);
    }
    Ok(Form {
        command: command.into(),
        values: v,
    })
}

/// A sheet reopens Add sheet with its name and size.
fn sheet_form(d: &Drawing, name: &str) -> Result<Form, EditFailure> {
    use runmat_cad::drawing::SheetSize;
    let sheet = d
        .document
        .sheets
        .iter()
        .find(|s| s.name == name)
        .ok_or_else(|| model(format!("the drawing has no sheet `{name}`")))?;
    let format = d
        .document
        .formats
        .iter()
        .find(|f| f.name == sheet.format)
        .ok_or_else(|| model(format!("the drawing has no format `{}`", sheet.format)))?;
    let size = match &format.size {
        SheetSize::Iso { name } | SheetSize::Ansi { name } => name.to_lowercase(),
        SheetSize::Custom { .. } => return Err(cannot("a sheet of a custom size")),
    };
    let mut v = Values::new();
    v.insert("name".into(), json!(name));
    v.insert("size".into(), json!(size));
    Ok(Form {
        command: "sheet.add".into(),
        values: v,
    })
}

/// The command that made the annotation, table or sheet `id` (`annotation:<id>`, `table:<name>`) and
/// the values that make it again.
pub fn item_form(path: &str, text: &str, files: &Files, id: &str) -> Result<Form, EditFailure> {
    let d = Drawing::open(path, text, files)?;
    if let Some(a) = id.strip_prefix("annotation:") {
        return annotation_form(&d, a);
    }
    if let Some(t) = id.strip_prefix("table:") {
        return table_form(&d, t);
    }
    if let Some(s) = id.strip_prefix("sheet:") {
        return sheet_form(&d, s);
    }
    Err(cannot("this item"))
}

/// The drawing's items, to tell which one a command added.
fn names(d: &Drawing) -> Vec<String> {
    let annotations = d
        .document
        .annotations
        .iter()
        .map(|a| format!("annotation:{}", a.id));
    let tables = d
        .document
        .tables
        .iter()
        .map(|t| format!("table:{}", t.name));
    let sheets = d
        .document
        .sheets
        .iter()
        .map(|s| format!("sheet:{}", s.name));
    annotations.chain(tables).chain(sheets).collect()
}

/// Whether `replace` names an item this module replaces.
pub fn is_item(id: &str) -> bool {
    id.starts_with("annotation:") || id.starts_with("table:") || id.starts_with("sheet:")
}

/// Confirm on an Edit reopened on `id`: the item is taken out (a revision or notes table gives
/// up its newest row), the command runs as it would to add it, and the item it adds takes the
/// old item's id and place. The command's result is diffed against the drawing as it was.
pub fn replace(
    path: &str,
    text: &str,
    files: &Files,
    command: &str,
    values: &Values,
    selection: &[String],
    id: &str,
) -> Option<Result<(Vec<FileEdit>, String), EditFailure>> {
    if !is_item(id) {
        return None;
    }
    Some((|| {
        let before = Drawing::open(path, text, files)?;
        // A tolerance, datum, target, finish or toleranced dimension comes out of the part's
        // PMI first: the command declares it again.
        let mut held_files = files.clone();
        let mut part = None;
        if let Some(annotation) = id
            .strip_prefix("annotation:")
            .and_then(|a| before.document.annotations.iter().find(|x| x.id == a))
        {
            if let Some(stripped) = super::reopen_pmi::strip(&before, annotation) {
                let (file, source) = stripped?;
                held_files.insert(file.clone(), source);
                part = Some(file);
            }
        }
        let files_in = &held_files;
        let mut without = Drawing::open(path, text, files_in)?;
        let mut old_at = None;
        let mut old_table_at = None;
        let mut old_sheet = None;
        if let Some(a) = id.strip_prefix("annotation:") {
            old_at = before
                .document
                .annotations
                .iter()
                .find(|x| x.id == a)
                .map(|x| x.at);
            without.document.annotations.retain(|x| x.id != a);
        } else if let Some(name) = id.strip_prefix("sheet:") {
            // The sheet comes out; its views and tables keep naming it until the new one
            // takes its place.
            let at = without
                .document
                .sheets
                .iter()
                .position(|x| x.name == name)
                .ok_or_else(|| model(format!("the drawing has no sheet `{name}`")))?;
            without.document.sheets.remove(at);
            old_sheet = Some(at);
        } else if let Some(t) = id.strip_prefix("table:") {
            let table = without
                .document
                .tables
                .iter_mut()
                .find(|x| x.name == t)
                .ok_or_else(|| model(format!("the drawing has no table `{t}`")))?;
            old_table_at = table.at;
            let emptied = match &mut table.kind {
                TableKind::Revision { rows } => {
                    rows.pop();
                    rows.is_empty()
                }
                TableKind::Notes { rows, .. } => {
                    rows.pop();
                    rows.is_empty()
                }
                _ => true,
            };
            if emptied {
                without.document.tables.retain(|x| x.name != t);
            }
        }
        let held = names(&without);
        let source = without.change()?.source;
        let (edits, summary) =
            drawing_edit(path, &source, files_in, command, values, selection)
                .ok_or_else(|| model(format!("`{command}` isn't a drawing command")))??;
        let written = edits
            .iter()
            .find(|(p, _, _)| p == path)
            .map(|(_, _, change)| change.source.clone())
            .unwrap_or(source);
        let mut after = Drawing::open(path, &written, files_in)?;
        // The item the command added takes the id and the place of the one it replaces.
        let added: Vec<String> = names(&after)
            .into_iter()
            .filter(|n| !held.contains(n))
            .collect();
        let was = id.split_once(':').map_or(id, |(_, n)| n);
        if id.starts_with("annotation:") {
            if let Some(new) = added.iter().find_map(|n| n.strip_prefix("annotation:")) {
                if let Some(a) = after.document.annotations.iter_mut().find(|a| a.id == new) {
                    a.id = was.to_owned();
                    if a.at == [0.0, 0.0] {
                        a.at = old_at.unwrap_or([0.0, 0.0]);
                    }
                }
            }
        } else if let Some(at) = old_sheet {
            // The new sheet takes the old one's place in the order (its number), and what was
            // on the old sheet moves to it when the name changed.
            if let Some(new) = added.iter().find_map(|n| n.strip_prefix("sheet:")) {
                if let Some(from) = after.document.sheets.iter().position(|s| s.name == new) {
                    let sheet = after.document.sheets.remove(from);
                    after
                        .document
                        .sheets
                        .insert(at.min(after.document.sheets.len()), sheet);
                }
                for v in after.document.views.iter_mut().filter(|v| v.sheet == was) {
                    v.sheet = new.to_owned();
                }
                for t in after.document.tables.iter_mut().filter(|t| t.sheet == was) {
                    t.sheet = new.to_owned();
                }
            }
        } else if let Some(new) = added.iter().find_map(|n| n.strip_prefix("table:")) {
            if let Some(t) = after.document.tables.iter_mut().find(|t| t.name == new) {
                t.name = was.to_owned();
                if t.at.is_none() {
                    t.at = old_table_at;
                }
            }
        }
        // The change is from the drawing as it stood.
        let mut final_doc = Drawing::open(path, text, files)?;
        final_doc.document = after.document;
        let mut out = vec![(path.to_owned(), text.to_owned(), final_doc.change()?)];
        // The part's PMI as the command left it, from the part as it stood.
        if let Some(file) = &part {
            let part_text = edits
                .iter()
                .find(|(p, _, _)| p == file)
                .map(|(_, _, change)| change.source.as_str())
                .or_else(|| files_in.get(file).map(String::as_str))
                .unwrap_or_default();
            let kept: Vec<&runmat_cad::drawing::Annotation> = final_doc
                .document
                .annotations
                .iter()
                .filter(|a| a.id != was)
                .collect();
            out.push(super::reopen_pmi::part_change(
                &before, file, part_text, &kept,
            )?);
        }
        out.extend(
            edits
                .into_iter()
                .filter(|(p, _, _)| p != path && Some(p) != part.as_ref()),
        );
        Ok((out, summary.replacen("Added", "Changed", 1)))
    })())
}
