//! `import * as arm from "arm.part"` and `import { oak } from "lib/shop.module"` in `.m` code.
//!
//! The compiler lowers each such line to `__runmat_import_from(from, names…)`. The names resolve
//! as a design file's imports do ([`runmat_cad::m_import`]), relative to the folder of the script
//! that holds the import (the working folder at the command line), and `//` paths from the
//! project root, the outermost folder above it that holds a `runmat.toml`. Values arrive in SI
//! units: numbers, text, and structs for materials and whole files.
//!
//! A part or an assembly imported whole also carries geometry and mass properties
//! when this process can regenerate it (native builds with the OCCT kernel).

use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use runmat_cad::m_import::{self, MValue};
use runmat_language::shared::resolve::ModuleFiles;
use runmat_value::{StructArray, StructValue, Tensor, UnboundedStructValueBuilder, Value};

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

async fn read_text(path: &str) -> Option<String> {
    let bytes = runmat_filesystem::read_async(Path::new(path)).await.ok()?;
    String::from_utf8(bytes).ok()
}

/// Runs `resolve` over the files it asks for, reading each missing one asynchronously, until it
/// asks for nothing new. Returns the result and the files read.
async fn with_files<T>(
    resolve: impl Fn(&dyn ModuleFiles) -> T,
) -> (T, BTreeMap<String, Option<String>>) {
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
            return (result, read);
        }
        for path in wanted {
            let text = read_text(&path).await;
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
    if names.is_empty() {
        let (whole, read) = with_files(|files| m_import::namespace(files, &importer, from)).await;
        let whole = whole.map_err(import_error)?;
        let MValue::Record(fields) = &whole else {
            return Ok(to_value(&whole));
        };
        let mut record = record_builder(fields);
        if let Some(MValue::Text(path)) = whole.field("path") {
            if let Some(Some(text)) = read.get(path).filter(|_| !path.ends_with(".module")) {
                add_geometry(&mut record, path, text).await?;
            }
        }
        return Ok(Value::Struct(record.finish()));
    }
    let (values, _) = with_files(|files| {
        names
            .iter()
            .map(|name| m_import::named(files, &importer, from, name))
            .collect::<Result<Vec<_>, _>>()
    })
    .await;
    let values = values.map_err(import_error)?;
    let mut out: Vec<Value> = values.iter().map(to_value).collect();
    if out.len() == 1 {
        return Ok(out.remove(0));
    }
    Ok(Value::output_list(out))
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
    record: &mut UnboundedStructValueBuilder,
    path: &str,
    text: &str,
) -> crate::BuiltinResult<()> {
    let snapshot = crate::geometry::design_source::script_geometry(Path::new(path), text).await;
    record.insert("units", Value::string("SI".to_owned()));
    record.insert("available", Value::Bool(snapshot.is_some()));
    let report = snapshot.unwrap_or_default();
    record.insert("ok", Value::Bool(report.ok));
    record.insert(
        "diagnostic_count",
        Value::Num(report.diagnostic_count as f64),
    );
    if !report.ok {
        return Ok(());
    }
    if let Some(area) = report.area {
        record.insert("area", Value::Num(area));
    }
    if let Some(b) = report.bbox {
        record.insert("bbox", matrix([b.min, b.max]));
    }
    if path.ends_with(".assembly") {
        let count = report.occurrences.len();
        let mut rows: Vec<StructValue> = report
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
        // One component is a scalar struct; none or several are a column of structs.
        let occurrences = if count == 1 {
            Value::Struct(rows.remove(0))
        } else {
            Value::StructArray(StructArray::new(rows, vec![count, 1]).map_err(import_error)?)
        };
        record.insert("occurrences", occurrences);
    } else {
        let areas = StructValue::from_fields_unbounded(
            report
                .region_areas
                .into_iter()
                .map(|(name, area)| (name, Value::Num(area))),
        );
        record.insert("region_areas", Value::Struct(areas));
    }
    if let Some(mass) = report.mass {
        if let Some(volume) = mass.volume {
            record.insert("volume", Value::Num(volume));
        }
        if let Some(total) = mass.total {
            record.insert("mass", Value::Num(total.mass));
            record.insert("cg", matrix([total.center]));
            record.insert("inertia", matrix(total.inertia));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests;
