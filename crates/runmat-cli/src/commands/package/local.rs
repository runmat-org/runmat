//! Install only the declared MATLAB roots from explicitly supplied local packages.
use anyhow::{bail, ensure, Context, Result};
use runmat_package::manifest::mpackage::{Definition, Language};
use std::{
    collections::{HashMap, HashSet},
    fs,
    path::{Path, PathBuf},
};

struct Input {
    root: PathBuf,
    definition: Definition,
    bytes: Vec<u8>,
}

impl Input {
    fn read(path: PathBuf) -> Result<Self> {
        let root = path
            .canonicalize()
            .with_context(|| format!("cannot open {}", path.display()))?;
        let file = root.join("resources/mpackage.json");
        ensure!(
            file.canonicalize()?.starts_with(&root),
            "package definition leaves its root"
        );
        let bytes = fs::read(&file)?;
        let definition = Definition::parse(&bytes)
            .map_err(|e| anyhow::anyhow!("invalid {}: {e}", file.display()))?;
        Ok(Self {
            root,
            definition,
            bytes,
        })
    }
}

fn visit<'a>(
    input: &'a Input,
    available: &HashMap<uuid::Uuid, &'a Input>,
    active: &mut HashSet<uuid::Uuid>,
    done: &mut HashSet<uuid::Uuid>,
    order: &mut Vec<&'a Input>,
) -> Result<()> {
    let id = input.definition.id;
    if done.contains(&id) {
        return Ok(());
    }
    ensure!(
        active.insert(id),
        "dependency cycle at {}",
        input.definition.name
    );
    for dep in &input.definition.dependencies {
        let child = available
            .get(&dep.id)
            .with_context(|| format!("missing local dependency {} ({})", dep.name, dep.id))?;
        ensure!(
            dep.accepts(&child.definition).map_err(anyhow::Error::msg)?,
            "incompatible dependency {} {}",
            dep.name,
            dep.compatible_versions
        );
        visit(child, available, active, done, order)?;
    }
    active.remove(&id);
    done.insert(id);
    order.push(input);
    Ok(())
}

fn copy_folder(source: &Path, dest: &Path) -> Result<()> {
    fs::create_dir_all(dest)?;
    for entry in fs::read_dir(source)? {
        let entry = entry?;
        let kind = entry.file_type()?;
        let name = entry.file_name();
        if name.to_string_lossy().starts_with('.') {
            continue;
        }
        let target = dest.join(name);
        if kind.is_dir() {
            copy_folder(&entry.path(), &target)?;
        } else if kind.is_file() {
            let mut output = fs::File::create_new(&target)?;
            std::io::copy(&mut fs::File::open(entry.path())?, &mut output)?;
        } else {
            bail!("unsupported package member {}", entry.path().display())
        }
    }
    Ok(())
}

pub(super) fn install(root: PathBuf, dependencies: Vec<PathBuf>, output: PathBuf) -> Result<()> {
    let inputs = std::iter::once(root)
        .chain(dependencies)
        .map(Input::read)
        .collect::<Result<Vec<_>>>()?;
    let package = &inputs[0].definition;
    let parent = output
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."))
        .canonicalize()?;
    ensure!(!output.try_exists()?, "destination already exists");
    let mut available = HashMap::new();
    let mut names = HashSet::new();
    for input in &inputs {
        ensure!(
            !parent.starts_with(&input.root),
            "destination must be outside package sources"
        );
        ensure!(
            available.insert(input.definition.id, input).is_none()
                && names.insert(input.definition.name.to_lowercase()),
            "duplicate package name or UUID"
        );
    }
    let mut order = Vec::new();
    visit(
        &inputs[0],
        &available,
        &mut HashSet::new(),
        &mut HashSet::new(),
        &mut order,
    )?;
    ensure!(
        order.len() == inputs.len(),
        "unreferenced dependency folder"
    );
    let staging = tempfile::tempdir_in(parent)?;
    let mut roots = Vec::new();
    for input in order.into_iter().rev() {
        let def = &input.definition;
        let prefix = if def.id == package.id {
            PathBuf::new()
        } else {
            PathBuf::from("dependencies").join(&def.name)
        };
        let base = staging.path().join(&prefix);
        fs::create_dir_all(base.join("resources"))?;
        std::io::Write::write_all(
            &mut fs::File::create_new(base.join("resources/mpackage.json"))?,
            &input.bytes,
        )?;
        for folder in &def.folders {
            ensure!(
                folder.languages == [Language::Matlab],
                "only MATLAB source folders are supported"
            );
            let path = input.root.join(&folder.path);
            ensure!(path.is_dir(), "package member must be a directory");
            if prefix.as_os_str().is_empty() {
                let first = folder.path.split('/').next().unwrap_or_default();
                ensure!(
                    !["resources", "dependencies", "runmat.toml", "runmat.json"]
                        .iter()
                        .any(|s| first.eq_ignore_ascii_case(s)),
                    "member folder overlaps generated project metadata"
                );
            }
            ensure!(
                path.canonicalize()?.starts_with(&input.root),
                "source folder leaves its package"
            );
            let relative = prefix.join(&folder.path);
            ensure!(
                !roots
                    .iter()
                    .any(|p: &PathBuf| p.starts_with(&relative) || relative.starts_with(p)),
                "overlapping source folders"
            );
            copy_folder(&path, &staging.path().join(&relative))?;
            roots.push(relative);
        }
    }
    ensure!(!roots.is_empty(), "no MATLAB source folders declared");
    let manifest = toml::to_string(&serde_json::json!({
        "package":{"name":package.name,"version":package.version.to_string()},
        "sources":{"roots":roots}
    }))?;
    let path = staging.path().join("runmat.toml");
    fs::write(&path, manifest)?;
    runmat_config::project::load_project_manifest(&path)?;
    fs::rename(staging.path(), &output)?;
    println!(
        "Installed {} {} in {}",
        package.name,
        package.version,
        output.display()
    );
    Ok(())
}
