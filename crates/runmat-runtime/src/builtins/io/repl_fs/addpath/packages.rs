//! Local package activation for the session search path.
use crate::builtins::common::{
    fs::path_to_string,
    path_state::{SearchPath, PATH_LIST_SEPARATOR},
    validation::value_text_scalar_string,
};
use crate::{call::BuiltinArguments, context::RuntimeContext, BuiltinResult, RuntimeError};
use runmat_filesystem as fs;
use runmat_macros::runtime_builtin;
use runmat_package::manifest::mpackage::{Definition, Language};
use runmat_types::StaticClassIdentity;
use runmat_value::{ObjectArray, ObjectInstance, UnboundedObjectBuilder, Value};
use std::{
    collections::{BTreeMap, HashSet},
    io::Write,
    path::PathBuf,
};
const CLASS: StaticClassIdentity = StaticClassIdentity::new("matlab.mpm.Package");
const MANIFEST: &str = "resources/mpackage.json";
fn error(detail: impl std::fmt::Display) -> RuntimeError {
    crate::build_runtime_error(format!("Package operation failed: {detail}"))
        .with_identifier("RunMat:mpm:InvalidPackage")
        .build()
}
fn text(value: &Value) -> BuiltinResult<String> {
    value_text_scalar_string(value).ok_or_else(|| error("expected scalar text"))
}
fn owner<'a>(
    context: &'a Option<RuntimeContext>,
    entry: &'static runmat_builtins::BuiltinCatalogEntry,
) -> BuiltinResult<&'a SearchPath> {
    crate::output_count::validate_fixed_outputs(
        entry.descriptor,
        &entry.descriptor.errors[1],
        entry.identity.name,
    )?;
    crate::context::host_allocation::require_unbounded_workspace(
        context.as_ref(),
        entry.identity.name,
        "package operations require unbounded host storage",
    )?;
    context
        .as_ref()
        .and_then(|r| r.search_path())
        .map(|p| p.as_ref())
        .ok_or_else(|| error("session search path unavailable"))
}
struct Package {
    root: PathBuf,
    def: Definition,
    display: String,
    summary: String,
}
impl Package {
    fn parse(root: PathBuf, bytes: &[u8]) -> BuiltinResult<Self> {
        let def = Definition::parse(bytes).map_err(error)?;
        let json: serde_json::Value = serde_json::from_slice(bytes).map_err(error)?;
        let display = json["displayName"].as_str().unwrap_or(&def.name).to_owned();
        let summary = json["summary"].as_str().unwrap_or_default().to_owned();
        Ok(Self {
            root,
            def,
            display,
            summary,
        })
    }
    async fn read(root: PathBuf) -> BuiltinResult<Self> {
        let path = fs::canonicalize_async(root.join(MANIFEST))
            .await
            .map_err(error)?;
        if !path.starts_with(&root) {
            return Err(error("manifest outside package"));
        }
        let bytes = fs::read_async(path).await.map_err(error)?;
        Self::parse(root, &bytes)
    }
    fn object(&self) -> ObjectInstance {
        let mut obj = UnboundedObjectBuilder::new(CLASS);
        for (key, s) in [
            ("Name", self.def.name.clone()),
            ("Version", self.def.version.to_string()),
            ("ID", self.def.id.to_string()),
            ("DisplayName", self.display.clone()),
            ("Summary", self.summary.clone()),
            ("PackageRoot", path_to_string(&self.root)),
        ] {
            obj.insert(key.into(), Value::String(s.into()));
        }
        obj.insert("Installed".into(), Value::Bool(true));
        obj.insert("Editable".into(), Value::Bool(true));
        obj.finish()
    }
    async fn folders(&self) -> BuiltinResult<Vec<String>> {
        let mut folders = vec![];
        for member in &self.def.folders {
            if member.languages != [Language::Matlab] {
                return Err(error("only MATLAB source folders can be activated"));
            }
            let path = fs::canonicalize_async(self.root.join(&member.path))
                .await
                .map_err(error)?;
            if path == self.root
                || !path.starts_with(&self.root)
                || !fs::metadata_async(&path).await.map_err(error)?.is_dir()
            {
                return Err(error("invalid package source folder"));
            }
            let path = path
                .to_str()
                .ok_or_else(|| error("invalid source folder encoding"))?;
            if path.contains(PATH_LIST_SEPARATOR) {
                return Err(error("source folder contains a path-list separator"));
            }
            folders.push(path.to_owned());
        }
        Ok(folders)
    }
}
#[runtime_builtin(
    name = "mpmlist",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::io::repl_fs::addpath::packages"
)]
async fn mpmlist_builtin(
    context: Option<RuntimeContext>,
    args: BuiltinArguments,
) -> BuiltinResult<Value> {
    let path = owner(&context, &runmat_builtins::MPMLIST_CATALOG_ENTRY)?;
    let mut name = None;
    let mut keyword = None;
    match args.len() {
        0 => (),
        1 => keyword = Some(text(args.get(0).unwrap())?.to_lowercase()),
        2 if text(args.get(0).unwrap())?.eq_ignore_ascii_case("Name") => {
            name = Some(text(args.get(1).unwrap())?)
        }
        _ => return Err(error("expected a keyword or Name filter")),
    }
    let mut objects = Vec::new();
    let mut roots = path.package_roots();
    // Only inspect the current project and its explicitly declared dependencies.
    let cwd = fs::current_dir().map_err(error)?;
    if fs::metadata_async(cwd.join("runmat.toml")).await.is_ok()
        && fs::metadata_async(cwd.join(MANIFEST)).await.is_ok()
    {
        let base = fs::canonicalize_async(cwd).await.map_err(error)?;
        let mut pending = vec![base.clone()];
        let mut seen = HashSet::new();
        while let Some(root) = pending.pop() {
            if !seen.insert(root.clone()) {
                continue;
            }
            let package = Package::read(root.clone()).await?;
            roots.entry(package.def.name.to_lowercase()).or_insert(root);
            for dep in &package.def.dependencies {
                let root = dependency_root(&base, &dep.name).await?;
                if !dep
                    .accepts(&Package::read(root.clone()).await?.def)
                    .map_err(error)?
                {
                    return Err(error("incompatible project dependency"));
                }
                pending.push(root);
            }
        }
    }
    for root in roots.into_values() {
        let package = Package::read(root).await?;
        if name.as_ref().is_some_and(|n| n != &package.def.name) {
            continue;
        }
        if keyword.as_ref().is_some_and(|k| {
            ![&package.def.name, &package.display, &package.summary]
                .iter()
                .any(|s| s.to_lowercase().contains(k.as_str()))
        }) {
            continue;
        }
        if crate::output_count::current_output_count() == Some(0) {
            crate::console::record_console_line(
                crate::console::ConsoleStream::Stdout,
                format!("{} {}", package.def.name, package.def.version),
            )?;
        }
        objects.push(package.object());
    }
    match objects.len() {
        1 => Ok(Value::Object(objects.remove(0))),
        n => ObjectArray::from_objects(CLASS, objects, vec![1, n])
            .map(Value::ObjectArray)
            .map_err(error),
    }
}

#[runtime_builtin(
    name = "mpmcreate",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::io::repl_fs::addpath::packages"
)]
async fn mpmcreate_builtin(
    context: Option<RuntimeContext>,
    name: Value,
    location: Value,
    options: BuiltinArguments,
) -> BuiltinResult<Value> {
    let path = owner(&context, &runmat_builtins::MPMCREATE_CATALOG_ENTRY)?;
    let name = text(&name)?;
    let root = PathBuf::from(text(&location)?);
    if root.as_os_str().is_empty() {
        return Err(error("empty package location"));
    }
    let mut json = serde_json::json!({"schemaVersion":"1.1.0","name":name,"version":"1.0.0","id":uuid::Uuid::new_v4().to_string()});
    if !options.len().is_multiple_of(2) {
        return Err(error("expected package name-value pairs"));
    }
    for i in (0..options.len()).step_by(2) {
        let key = match text(options.get(i).unwrap())?.to_ascii_lowercase().as_str() {
            "id" => "id",
            "version" => "version",
            "displayname" => "displayName",
            "summary" => "summary",
            _ => return Err(error("unsupported package option")),
        };
        json[key] = text(options.get(i + 1).unwrap())?.into();
    }
    Definition::parse(&serde_json::to_vec(&json).map_err(error)?).map_err(error)?;
    fs::create_dir_all_async(&root).await.map_err(error)?;
    let root = fs::canonicalize_async(root).await.map_err(error)?;
    let mut folders = Vec::new();
    for entry in fs::read_dir_async(&root).await.map_err(error)? {
        let name = entry
            .file_name()
            .to_str()
            .ok_or_else(|| error("invalid directory name"))?;
        if entry.file_type() == fs::FsFileType::Directory
            && !name.starts_with('.')
            && !name.eq_ignore_ascii_case("resources")
            && !name.eq_ignore_ascii_case("dependencies")
        {
            folders.push(name.to_string());
        }
    }
    folders.sort();
    json["folders"] = serde_json::Value::Array(
        folders
            .iter()
            .map(|f| serde_json::json!({"path":f,"languages":["matlab"]}))
            .collect(),
    );
    let bytes = serde_json::to_vec_pretty(&json).map_err(error)?;
    let package = Package::parse(root, &bytes)?;
    activate(path, package, Some(&bytes)).await
}
#[runtime_builtin(
    name = "mpminstall",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::io::repl_fs::addpath::packages"
)]
async fn mpminstall_builtin(
    context: Option<RuntimeContext>,
    location: Value,
) -> BuiltinResult<Value> {
    let path = owner(&context, &runmat_builtins::MPMINSTALL_CATALOG_ENTRY)?;
    let root = fs::canonicalize_async(text(&location)?)
        .await
        .map_err(error)?;
    let package = Package::read(root).await?;
    activate(path, package, None).await
}
async fn dependency_root(base: &std::path::Path, name: &str) -> BuiltinResult<PathBuf> {
    let expected = base.join("dependencies").join(name);
    let root = fs::canonicalize_async(&expected).await.map_err(error)?;
    if root != expected || !root.starts_with(base) {
        return Err(error("invalid dependency directory"));
    }
    Ok(root)
}
async fn activate(
    path: &SearchPath,
    main: Package,
    new_manifest: Option<&[u8]>,
) -> BuiltinResult<Value> {
    let generation = path.generation();
    let mut roots = path.package_roots();
    let mut selected = BTreeMap::new();
    let mut ids = BTreeMap::new();
    for root in roots.values() {
        let previous = Package::read(root.clone()).await?;
        if ids.insert(previous.def.id, previous.root).is_some() {
            return Err(error("duplicate package UUID"));
        }
    }
    let object = main.object();
    let base = main.root.clone();
    let mut pending = vec![main];
    let mut directories = Vec::new();
    while let Some(package) = pending.pop() {
        let key = package.def.name.to_lowercase();
        if let Some(root) = roots.get(&key) {
            if root != &package.root {
                return Err(error("another installation has the same package name"));
            }
        }
        if ids
            .insert(package.def.id, package.root.clone())
            .is_some_and(|root| root != package.root)
        {
            return Err(error("duplicate package UUID"));
        }
        directories.extend(package.folders().await?);
        roots.insert(key.clone(), package.root.clone());
        selected.insert(key.clone(), package);
        for dependency in &selected[&key].def.dependencies {
            let name = dependency.name.to_lowercase();
            if selected.contains_key(&name)
                || pending.iter().any(|p| p.def.name.to_lowercase() == name)
            {
                continue;
            }
            let root = if let Some(root) = roots.get(&name) {
                root.clone()
            } else {
                dependency_root(&base, &dependency.name).await?
            };
            let dep = Package::read(root).await?;
            if !dependency.accepts(&dep.def).map_err(error)? {
                return Err(error("incompatible package dependency"));
            }
            pending.push(dep);
        }
    }
    let mut ready = HashSet::new();
    while ready.len() < selected.len() {
        let count = ready.len();
        for package in selected.values() {
            if ready.contains(&package.def.id) {
                continue;
            }
            if package
                .def
                .dependencies
                .iter()
                .all(|d| ready.contains(&d.id))
            {
                for d in &package.def.dependencies {
                    let dep = selected
                        .get(&d.name.to_lowercase())
                        .ok_or_else(|| error("missing dependency"))?;
                    if !d.accepts(&dep.def).map_err(error)? {
                        return Err(error("incompatible package dependency"));
                    }
                }
                ready.insert(package.def.id);
            }
        }
        if count == ready.len() {
            return Err(error("unresolved or cyclic dependencies"));
        }
    }
    let entries = super::operation::plan_from(
        super::arguments::Request {
            directories,
            position: super::arguments::Position::Begin,
        },
        path.snapshot(),
    )
    .await?;
    if let Some(bytes) = new_manifest {
        let resources = base.join("resources");
        fs::create_dir_all_async(&resources).await.map_err(error)?;
        if fs::canonicalize_async(&resources).await.map_err(error)? != resources {
            return Err(error("resources cannot be a symlink"));
        }
        let mut output = fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open_async(base.join(MANIFEST))
            .await
            .map_err(error)?;
        output.write_all(bytes).map_err(error)?;
        output.flush_async().await.map_err(error)?;
    }
    path.install_packages(generation, roots, entries)?;
    Ok(Value::Object(object))
}
