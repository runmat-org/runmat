//! `import * as arm from "arm.part"` and `import { oak } from "lib/shop.module"` in `.m` code.
//!
//! The compiler lowers each such line to `__runmat_import_from(from, names…)`. The names resolve
//! as a design file's imports do ([`runmat_cad::m_import`]), relative to the folder of the script
//! that holds the import (the working folder at the command line), and `//` paths from the
//! project root, the outermost folder above it that holds a `runmat.toml`. Design quantities
//! retain their declared units and expose SI numbers for arithmetic.
//!
//! A part or an assembly imported whole also carries geometry and mass properties
//! when this process can regenerate it (native builds with the OCCT kernel).

use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use runmat_cad::m_import::{self, MValue};
use runmat_language::shared::resolve::ModuleFiles;
use runmat_value::{
    StructArray, StructValue, Tensor, UnboundedObjectBuilder, UnboundedStructValueBuilder, Value,
};

const ERROR_ID: &str = "RunMat:import:NotResolved";

fn import_error(message: impl Into<String>) -> crate::RuntimeError {
    crate::build_runtime_error(format!("import: {}", message.into()))
        .with_builtin("import")
        .with_identifier(ERROR_ID)
        .build()
}

/// The script holding the import, as a slash-separated path. At the command line it is the
/// working folder (`<folder>/`), so paths resolve against it and `//` finds the project root
/// above it.
fn importer() -> String {
    crate::source_context::current_source_info()
        .and_then(|source| source.lexical_file_fullpath_name().map(str::to_owned))
        .or_else(|| {
            runmat_filesystem::current_dir()
                .ok()
                .map(|dir| format!("{}/", dir.to_string_lossy().trim_end_matches(['/', '\\'])))
        })
        .map(|path| path.replace('\\', "/"))
        .unwrap_or_default()
}

/// Files read so far; a miss is recorded for the next round, as the design closure does.
struct Recorded<'a> {
    read: &'a BTreeMap<String, Option<String>>,
    wanted: RefCell<BTreeSet<String>>,
}

impl ModuleFiles for Recorded<'_> {
    fn text(&self, path: &str) -> Option<String> {
        match self.read.get(path) {
            Some(text) => text.clone(),
            None => {
                self.wanted.borrow_mut().insert(path.to_owned());
                None
            }
        }
    }
}

async fn read_text(path: &str) -> crate::BuiltinResult<Option<String>> {
    match runmat_filesystem::read_async(Path::new(path)).await {
        Ok(bytes) => String::from_utf8(bytes)
            .map(Some)
            .map_err(|e| import_error(format!("{path}: expected UTF-8: {e}"))),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(import_error(format!("cannot read {path}: {e}"))),
    }
}

/// Runs `resolve` over the files it asks for, reading each missing one asynchronously, until it
/// asks for nothing new. Returns the result and the files read.
async fn with_files<T>(
    resolve: impl Fn(&dyn ModuleFiles) -> T,
) -> crate::BuiltinResult<(T, BTreeMap<String, Option<String>>)> {
    let mut read = BTreeMap::new();
    loop {
        let (result, wanted) = {
            let files = Recorded {
                read: &read,
                wanted: RefCell::default(),
            };
            let result = resolve(&files);
            (result, files.wanted.into_inner())
        };
        if wanted.is_empty() {
            return Ok((result, read));
        }
        for path in wanted {
            let text = read_text(&path).await?;
            read.insert(path, text);
        }
    }
}

fn record_builder(fields: &[(String, MValue)]) -> UnboundedStructValueBuilder {
    let mut record = UnboundedStructValueBuilder::with_capacity(fields.len());
    for (name, value) in fields {
        record.insert(name.clone(), to_value(value));
    }
    record
}

fn to_value(value: &MValue) -> Value {
    match value {
        MValue::Object(class, fields) => Value::Object(object_builder(class, fields).finish()),
        MValue::Pending(_) => Value::Tensor(Tensor::zeros2(0, 0)),
        MValue::Bool(v) => Value::Bool(*v),
        MValue::Number(n) => Value::Num(*n),
        MValue::Text(t) => Value::string(t.clone()),
        MValue::Matrix(rows, cols, data) => Tensor::new(data.clone(), vec![*rows, *cols])
            .map(Value::Tensor)
            .unwrap_or(Value::Num(f64::NAN)),
        MValue::Record(fields) => Value::Struct(record_builder(fields).finish()),
    }
}

fn text_argument(value: &Value) -> crate::BuiltinResult<String> {
    crate::builtins::common::tensor::value_to_string(value)
        .ok_or_else(|| import_error("the import path and names must be text"))
}

#[runmat_macros::runtime_builtin(
    name = "__runmat_import_from",
    binding_variant = "default",
    builtin_path = "crate::builtins::introspection::import_from"
)]
pub async fn import_from_builtin(
    args: crate::call::BuiltinArguments,
) -> crate::BuiltinResult<Value> {
    let view = args.view();
    let mut texts = Vec::new();
    for value in view.iter() {
        texts.push(text_argument(value)?);
    }
    let Some((from, names)) = texts.split_first() else {
        return Err(import_error("an import names the file it reads"));
    };
    let importer = importer();
    let (values, read) = with_files(|files| {
        if names.is_empty() {
            return m_import::namespace(files, &importer, from).map(|v| vec![v]);
        }
        names
            .iter()
            .map(|name| m_import::named(files, &importer, from, name))
            .collect()
    })
    .await?;
    let mut out = Vec::new();
    for value in values.map_err(import_error)? {
        let text = match value.field("path") {
            Some(MValue::Text(path)) => read.get(path).and_then(Option::as_deref),
            _ => None,
        };
        out.push(materialize(&value, text).await?);
    }
    if out.len() == 1 {
        return Ok(out.remove(0));
    }
    Ok(Value::output_list(out))
}

fn object_builder(class: &str, fields: &[(String, MValue)]) -> UnboundedObjectBuilder {
    let mut obj = UnboundedObjectBuilder::new(class.to_owned());
    for (key, v) in fields {
        if matches!(key.as_str(), "occurrences" | "region_areas")
            && matches!(class, "design.Part" | "design.Assembly")
        {
            continue;
        }
        if matches!(v, MValue::Pending(_)) || matches!(v.field("si"), Some(MValue::Pending(_))) {
            continue;
        }
        obj.insert(key.clone(), to_value(v));
    }
    obj
}

async fn materialize(value: &MValue, text: Option<&str>) -> crate::BuiltinResult<Value> {
    if let MValue::Object(class @ ("design.Part" | "design.Assembly"), fields) = value {
        let Some(MValue::Text(path)) = value.field("path") else {
            return Err(import_error("missing design path"));
        };
        let mut obj = object_builder(class, fields);
        add_geometry(
            &mut obj,
            path,
            text.ok_or_else(|| import_error(format!("missing {path}")))?,
            value,
        )
        .await?;
        return Ok(Value::Object(obj.finish()));
    }
    Ok(to_value(value))
}

#[runmat_macros::runtime_builtin(
    name = "design_run",
    binding_variant = "default",
    builtin_path = "crate::builtins::introspection::import_from"
)]
pub async fn design_run_builtin(
    args: crate::call::BuiltinArguments,
) -> crate::BuiltinResult<Value> {
    let view = args.view();
    let mut args = view.iter();
    let Some(Value::Object(design)) = args.next() else {
        return Err(import_error("design_run expects an imported design"));
    };
    if !matches!(
        design.class_name().display_name(),
        "design.Part" | "design.Assembly" | "design.Circuit" | "design.Study"
    ) {
        return Err(import_error("expected an imported design"));
    }
    let path = text_argument(
        design
            .property("path")
            .ok_or_else(|| import_error("missing design path"))?,
    )?;
    let mut set = Vec::new();
    while let Some(name) = args.next() {
        let name = text_argument(name)?;
        let v = args
            .next()
            .ok_or_else(|| import_error(format!("missing value for {name}")))?;
        let written = match v {
            Value::Num(n) if n.is_finite() => n.to_string(),
            Value::Object(q) if q.class_name().display_name() == "design.Quantity" => {
                let Some(Value::Num(n)) = q.property("si") else {
                    return Err(import_error("expected scalar quantity"));
                };
                let unit = text_argument(
                    q.property("si_unit")
                        .ok_or_else(|| import_error("missing SI unit"))?,
                )?;
                format!("{n} {unit}")
            }
            _ => text_argument(v)?,
        };
        set.push((name, written));
    }
    let (result, _) = with_files(|files| m_import::run(files, &path, &set)).await?;
    let (mut value, text) = result.map_err(import_error)?;
    if let MValue::Object("design.Study", fields) = &mut value {
        let (data, results) =
            crate::builtins::fea::execute_imported_study(path, Some(text)).await?;
        for assessment in &data.assessments {
            let result = &assessment.result;
            let mut check = vec![
                (
                    "status".into(),
                    MValue::Text(format!("{:?}", result.status)),
                ),
                ("output".into(), MValue::Text(result.output_id.clone())),
            ];
            if let Some(summary) = &assessment.summary_line {
                check.push(("summary_line".into(), MValue::Text(summary.clone())))
            }
            for (key, group) in fields.iter_mut() {
                let MValue::Record(items) = group else {
                    continue;
                };
                if key == "checks" {
                    let Some((_, slot)) = items
                        .iter_mut()
                        .find(|(name, _)| name == &result.assessment_id)
                    else {
                        return Err(import_error(format!(
                            "unknown published check {}",
                            result.assessment_id
                        )));
                    };
                    *slot = MValue::Object("design.Check", check.clone());
                }
                if key == "outputs" {
                    if let Some(measured) = result.measured {
                        let dim = measured.descriptor();
                        let quantity = m_import::quantity(
                            runmat_cad::value::kind_name(dim),
                            runmat_cad::value::si_symbol(dim),
                            MValue::Number(measured.canonical_value()),
                        );
                        if let Some((_, MValue::Object(_, props))) =
                            items.iter_mut().find(|(name, _)| name == &result.output_id)
                        {
                            props.retain(|(k, _)| k != "value");
                            props.push(("value".into(), quantity));
                        }
                    }
                }
            }
        }
        let mut object = object_builder("design.Study", fields);
        object.insert("results".into(), results);
        object.insert("ok".into(), Value::Bool(data.numerically_acceptable));
        return Ok(Value::Object(object.finish()));
    }
    materialize(&value, Some(&text)).await
}

fn measured(schema: &MValue, key: &str, value: Value) -> Value {
    let Some(MValue::Object(class, fields)) = schema.field(key) else {
        unreachable!("unknown geometry result {key}")
    };
    let mut object = object_builder(class, fields);
    object.insert("si".into(), value);
    Value::Object(object.finish())
}

fn matrix<const R: usize, const C: usize>(rows: [[f64; C]; R]) -> Value {
    let data = (0..C).flat_map(|c| rows.map(|row| row[c])).collect();
    Value::Tensor(Tensor::new(data, vec![R, C]).expect("fixed matrix dimensions"))
}

fn transform(t: &runmat_cad::regen::kernel::Transform) -> Value {
    let mut rows = [[0.0; 4]; 4];
    for (i, row) in rows.iter_mut().take(3).enumerate() {
        row[..3].copy_from_slice(&t.rotation[i]);
        row[3] = t.translation[i];
    }
    rows[3][3] = 1.0;
    matrix(rows)
}

async fn add_geometry(
    record: &mut UnboundedObjectBuilder,
    path: &str,
    text: &str,
    schema: &MValue,
) -> crate::BuiltinResult<()> {
    let snapshot = crate::geometry::design_source::script_geometry(Path::new(path), text).await;
    record.insert("units".into(), Value::string("SI".to_owned()));
    record.insert("available".into(), Value::Bool(snapshot.is_ok()));
    let issue = snapshot.as_ref().err().cloned();
    let report = snapshot.unwrap_or_default();
    record.insert("ok".into(), Value::Bool(report.ok));
    record.insert(
        "diagnostic_count".into(),
        Value::Num(report.diagnostic_count as f64),
    );
    let diagnostics = if let Some(issue) = issue {
        issue
    } else if !report.ok && report.diagnostics.is_empty() {
        format!("{path}: regeneration failed")
    } else {
        report.diagnostics.join("\n")
    };
    record.insert("diagnostics".into(), Value::string(diagnostics));
    if !report.ok {
        return Ok(());
    }
    if let Some(MValue::Record(outputs)) = schema.field("outputs") {
        let mut resolved = UnboundedStructValueBuilder::with_capacity(outputs.len());
        for (name, value) in outputs {
            let MValue::Object(class, fields) = value else {
                continue;
            };
            let mut body = object_builder(class, fields);
            if let Some(result) = report.outputs.get(name) {
                body.insert(
                    "volume".into(),
                    measured(value, "volume", Value::Num(result.volume)),
                );
                body.insert(
                    "area".into(),
                    measured(value, "area", Value::Num(result.area)),
                );
                match &result.mass {
                    Ok(m) => body.insert("mass".into(), measured(value, "mass", Value::Num(*m))),
                    Err(e) => body.insert("mass_issue".into(), Value::string(e.clone())),
                };
            }
            resolved.insert(name.clone(), Value::Object(body.finish()));
        }
        record.insert("outputs".into(), Value::Struct(resolved.finish()));
    }
    if let Some(MValue::Record(published)) = schema.field("published") {
        let mut resolved = record_builder(published);
        for (name, si) in report.published {
            if let Some(group) = schema
                .field("published")
                .filter(|group| group.field(&name).is_some())
            {
                resolved.insert(name.clone(), measured(group, &name, Value::Num(si)));
            }
        }
        record.insert("published".into(), Value::Struct(resolved.finish()));
    }
    if let Some(area) = report.area {
        record.insert("area".into(), measured(schema, "area", Value::Num(area)));
    }
    if let Some(b) = report.bbox {
        record.insert(
            "bbox".into(),
            measured(schema, "bbox", matrix([b.min, b.max])),
        );
    }
    if path.ends_with(".assembly") {
        let count = report.occurrences.len();
        let mut rows: Vec<_> = report
            .occurrences
            .into_iter()
            .map(|o| {
                let b = o.bbox;
                StructValue::from_fields_unbounded([
                    ("name".into(), Value::string(o.name)),
                    ("path".into(), Value::string(o.path)),
                    ("file".into(), Value::string(o.file)),
                    ("local".into(), transform(&o.local)),
                    ("world".into(), transform(&o.world)),
                    (
                        "bbox".into(),
                        if b.is_empty() {
                            Value::Tensor(Tensor::zeros2(0, 0))
                        } else {
                            matrix([b.min, b.max])
                        },
                    ),
                ])
            })
            .collect();
        let occurrences = if count == 1 {
            Value::Struct(rows.remove(0))
        } else {
            Value::StructArray(StructArray::new(rows, vec![count, 1]).map_err(import_error)?)
        };
        record.insert("occurrences".into(), occurrences);
    } else {
        let areas = StructValue::from_fields_unbounded(report.region_areas.into_iter().map(
            |(name, area)| {
                (
                    name,
                    to_value(&m_import::quantity("area", "m^2", MValue::Number(area))),
                )
            },
        ));
        record.insert("region_areas".into(), Value::Struct(areas));
    }
    if let Some(mass) = report.mass {
        record.insert(
            "volume".into(),
            measured(schema, "volume", Value::Num(mass.volume)),
        );
        if let Some(issue) = mass.unknown {
            record.insert("mass_issue".into(), Value::string(issue));
        }
        if let Some(total) = mass.total {
            record.insert(
                "mass".into(),
                measured(schema, "mass", Value::Num(total.mass)),
            );
            record.insert("cg".into(), measured(schema, "cg", matrix([total.center])));
            record.insert(
                "inertia".into(),
                measured(schema, "inertia", matrix(total.inertia)),
            );
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests;
