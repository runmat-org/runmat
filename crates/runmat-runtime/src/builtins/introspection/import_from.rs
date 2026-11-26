//! `import * as arm from "arm.part"` and `import { oak } from "lib/shop.module"` in `.m` code.
//!
//! The compiler lowers each such line to `__runmat_import_from(from, names…)`. The names resolve
//! as a design file's imports do ([`runmat_cad::m_import`]), relative to the folder of the script
//! that holds the import (the working folder at the command line), and `//` paths from the
//! project root, the outermost folder above it that holds a `runmat.toml`. Values arrive in SI
//! units: numbers, text, and structs for materials and whole files.
//!
//! A part or an assembly imported whole also carries its mass properties (`mass`, `volume`,
//! `cg`, `inertia`) when this process can regenerate it (native builds with the OCCT kernel).

use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use runmat_cad::m_import::{self, MValue};
use runmat_language::shared::resolve::ModuleFiles;
use runmat_value::{Tensor, UnboundedStructValueBuilder, Value};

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

fn to_value(value: &MValue) -> Value {
    match value {
        MValue::Number(n) => Value::Num(*n),
        MValue::Text(t) => Value::string(t.clone()),
        MValue::Matrix(rows, cols, data) => Tensor::new(data.clone(), vec![*rows, *cols])
            .map(Value::Tensor)
            .unwrap_or(Value::Num(f64::NAN)),
        MValue::Record(fields) => {
            let mut s = UnboundedStructValueBuilder::new();
            for (name, v) in fields {
                s.insert(name.clone(), to_value(v));
            }
            Value::Struct(s.finish())
        }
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
        let mut whole = whole.map_err(import_error)?;
        if let Some(MValue::Text(path)) = whole.field("path").cloned() {
            if let MValue::Record(fields) = &mut whole {
                fields.extend(mass_fields(&path, &read).await);
            }
        }
        return Ok(to_value(&whole));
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

/// `mass` (kg), `volume` (m³), `cg` (1×3, m) and `inertia` (3×3 about `cg`, kg·m²) of a part or
/// assembly, when this process can regenerate it. A module, or a build without a kernel, adds
/// nothing; a design that fails to regenerate adds nothing either, and its inputs and materials
/// still read.
async fn mass_fields(path: &str, read: &BTreeMap<String, Option<String>>) -> Vec<(String, MValue)> {
    let Some(Some(text)) = read.get(path) else {
        return Vec::new();
    };
    if path.ends_with(".module") {
        return Vec::new();
    }
    let Ok(report) =
        crate::geometry::design_source::design_mass_async(Path::new(path), text.clone()).await
    else {
        return Vec::new();
    };
    let mut out = vec![("volume".to_string(), MValue::Number(report.volume))];
    if let Some(total) = report.total {
        out.push(("mass".to_string(), MValue::Number(total.mass)));
        out.push((
            "cg".to_string(),
            MValue::Matrix(1, 3, total.center.to_vec()),
        ));
        // Column-major.
        let column_major: Vec<f64> = (0..3)
            .flat_map(|c| (0..3).map(move |r| (r, c)))
            .map(|(r, c)| total.inertia[r][c])
            .collect();
        out.push(("inertia".to_string(), MValue::Matrix(3, 3, column_major)));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use futures::executor::block_on;

    fn write(dir: &Path, path: &str, text: &str) {
        let full = dir.join(path);
        std::fs::create_dir_all(full.parent().unwrap()).unwrap();
        std::fs::write(full, text).unwrap();
    }

    fn call(args: Vec<Value>) -> crate::BuiltinResult<Value> {
        let args = crate::execution::RootedValues::new(args)
            .expect("ordinary import fixture arguments")
            .into();
        block_on(import_from_builtin(args))
    }

    #[test]
    fn named_and_whole_file_imports_read_values_in_si_units() {
        let dir = tempfile::tempdir().unwrap();
        write(
            dir.path(),
            "lib/shop.module",
            "material oak = { mass_density = 700 kg/m^3 }\ninput wall_t : length = 3 mm\n",
        );
        let module = dir.path().join("lib/shop.module");
        let from = Value::string(module.to_string_lossy().replace('\\', "/"));
        let wall = call(vec![from.clone(), Value::string("wall_t".to_string())]).unwrap();
        assert_eq!(wall, Value::Num(0.003));
        let shop = call(vec![from.clone()]).unwrap();
        let Value::Struct(shop) = shop else {
            panic!("a whole-file import is a struct")
        };
        let Some(Value::Struct(oak)) = shop.fields.get("oak") else {
            panic!("oak is a struct")
        };
        assert_eq!(oak.fields.get("mass_density"), Some(&Value::Num(700.0)));
        let err = call(vec![from, Value::string("wal_t".to_string())]).unwrap_err();
        assert!(
            err.message().contains("did you mean `wall_t`"),
            "{}",
            err.message()
        );
        let missing = dir.path().join("lib/none.module");
        let err = call(vec![
            Value::string(missing.to_string_lossy().replace('\\', "/")),
            Value::string("oak".to_string()),
        ])
        .unwrap_err();
        assert!(err.message().contains("no file"), "{}", err.message());
    }
}
