//! A design workspace read from disk, for command-line callers (`runmat check`, `runmat design`,
//! `runmat test`): every design file and model library under a folder.

use crate::Files;
use std::io;
use std::path::{Component, Path, PathBuf};

/// The extensions read: design files, the circuit lock, STEP inputs, the model libraries
/// (`.lib`, `.cir`, `.sp`) that simulation sections include, the `.m` functions design values
/// call, and the SVG logos title blocks draw.
pub const DESIGN_EXTENSIONS: &[&str] = &[
    ".part",
    ".assembly",
    ".drawing",
    ".circuit",
    ".circuit.layout",
    ".circuit.lock",
    ".module",
    ".step",
    ".stp",
    ".lib",
    ".cir",
    ".sp",
    ".m",
    ".svg",
];

/// The workspace a design file is read in when no `--root` names one: its project, the
/// nearest folder at or above the file's own that holds a `runmat.toml`, so a drawing in
/// `drawings/` resolves models it names `from = ".."`; else the file's folder.
pub fn project_root(file: &Path) -> PathBuf {
    let folder = file.parent().unwrap_or(Path::new("/"));
    folder
        .ancestors()
        .find(|dir| dir.join("runmat.toml").is_file())
        .unwrap_or(folder)
        .to_path_buf()
}

/// Every design file under `dir`, and every `runmat.toml` (the project roots `//` paths start
/// at), keyed by [`source_path`]. Hidden folders, `target` and `node_modules` are skipped.
pub fn read_workspace(dir: &Path) -> Files {
    let mut files = Files::new();
    walk(dir, &mut files, 0);
    files
}

fn walk(dir: &Path, files: &mut Files, depth: usize) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for e in entries.flatten() {
        let p = e.path();
        let name = e.file_name().to_string_lossy().into_owned();
        if name.starts_with('.') || name == "target" || name == "node_modules" {
            continue;
        }
        if p.is_dir() && depth < 12 {
            walk(&p, files, depth + 1);
        } else if DESIGN_EXTENSIONS
            .iter()
            .any(|x| name.to_ascii_lowercase().ends_with(x))
            || name == runmat_language::semantic::workspace_path::PROJECT_MANIFEST
        {
            if let Ok(text) = std::fs::read_to_string(&p) {
                files.insert(source_path(&p), text);
            }
        }
    }
}

/// Serialize a native path into the design compilers' normalized, slash-separated namespace.
pub fn source_path(path: &Path) -> String {
    #[cfg(windows)]
    {
        runmat_language::semantic::workspace_path::normalize(
            &path.to_string_lossy().replace('\\', "/"),
        )
    }
    #[cfg(not(windows))]
    {
        path.to_string_lossy().into_owned()
    }
}

/// Resolve an existing workspace file's logical path for native settings publication.
pub fn physical_path(root: &Path, source: &str) -> io::Result<PathBuf> {
    let root_source = source_path(root);
    let relative = Path::new(source)
        .strip_prefix(Path::new(&root_source))
        .map_err(|_| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                "design path is outside its workspace",
            )
        })?;
    output_path(root, relative)
}

/// Keep exported files beneath the caller's output folder.
pub fn output_path(root: &Path, relative: &Path) -> io::Result<PathBuf> {
    if relative.as_os_str().is_empty()
        || relative
            .components()
            .any(|part| !matches!(part, Component::Normal(_)))
    {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "design path must name a file within its workspace",
        ));
    }
    Ok(root.join(relative))
}

/// Writes `bytes` to `relative` under `folder` and returns the file's path.
///
/// The file is written whole beside its place and then moved into it, so a reader sees the old
/// file or the new one. The write stays under `folder`: a link in the way, as the file or as a
/// folder on the way to it, is refused. A file already there is replaced.
pub fn write_under(folder: &Path, relative: &Path, bytes: &[u8]) -> io::Result<PathBuf> {
    let target = output_path(folder, relative)?;
    std::fs::create_dir_all(folder)?;
    let mut at = folder.to_path_buf();
    for part in relative.parent().into_iter().flat_map(Path::components) {
        at.push(part);
        match std::fs::symlink_metadata(&at) {
            Ok(found) if found.is_dir() => {}
            Ok(_) => return Err(in_the_way(&at)),
            Err(e) if e.kind() == io::ErrorKind::NotFound => std::fs::create_dir(&at)?,
            Err(e) => return Err(e),
        }
    }
    let existing = match std::fs::symlink_metadata(&target) {
        Ok(found) if found.is_file() => Some(found.permissions()),
        Ok(_) => return Err(in_the_way(&target)),
        Err(e) if e.kind() == io::ErrorKind::NotFound => None,
        Err(e) => return Err(e),
    };
    let (mut file, temporary) = temporary_in(&at)?;
    let written = io::Write::write_all(&mut file, bytes)
        .and_then(|()| match existing {
            Some(permissions) => file.set_permissions(permissions),
            None => Ok(()),
        })
        .and_then(|()| file.sync_all());
    drop(file);
    let moved = written.and_then(|()| std::fs::rename(&temporary, &target));
    if moved.is_err() {
        let _ = std::fs::remove_file(&temporary);
    }
    moved.map(|()| target)
}

/// Writes a design file of the workspace at `root` by its logical path. A link inside the
/// workspace is followed; one that leaves it is refused.
pub fn write_source(root: &Path, source: &str, bytes: &[u8]) -> io::Result<PathBuf> {
    let path = physical_path(root, source)?;
    let folder = std::fs::canonicalize(root)?;
    let resolved = match std::fs::canonicalize(&path) {
        Ok(resolved) => resolved,
        Err(e) if e.kind() == io::ErrorKind::NotFound => {
            folder.join(path.strip_prefix(root).unwrap_or(&path))
        }
        Err(e) => return Err(e),
    };
    let relative = resolved.strip_prefix(&folder).map_err(|_| {
        io::Error::new(
            io::ErrorKind::InvalidInput,
            "this file is a link that leaves the workspace",
        )
    })?;
    write_under(&folder, relative, bytes)?;
    Ok(path)
}

/// A new file in `folder` that nothing else has.
fn temporary_in(folder: &Path) -> io::Result<(std::fs::File, PathBuf)> {
    use std::sync::atomic::{AtomicU64, Ordering};
    static NEXT: AtomicU64 = AtomicU64::new(0);
    loop {
        let path = folder.join(format!(
            ".runmat-write-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        match std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&path)
        {
            Ok(file) => return Ok((file, path)),
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => {}
            Err(e) => return Err(e),
        }
    }
}

fn in_the_way(path: &Path) -> io::Error {
    io::Error::new(
        io::ErrorKind::AlreadyExists,
        format!(
            "{} is a link or not a plain file, so it was left as it is. Remove it or choose another folder",
            path.display()
        ),
    )
}

/// A `.circuit` or `.circuit.layout` path: the files the circuit checks run on.
pub fn is_circuit_file(path: &Path) -> bool {
    let name = path
        .file_name()
        .map(|n| n.to_string_lossy())
        .unwrap_or_default();
    name.ends_with(".circuit") || name.ends_with(".circuit.layout")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn native_workspace_paths_round_trip_and_confine_settings_writes() {
        #[cfg(windows)]
        let roots = [r"\\?\C:\project", r"\\?\UNC\server\share\project"];
        #[cfg(not(windows))]
        let roots = ["/project"];
        for root in roots {
            let root = Path::new(root);
            let file = root.join("models/board.circuit.layout");
            let source = source_path(&file);
            assert_eq!(physical_path(root, &source).unwrap(), file);
            assert!(physical_path(
                root,
                &format!("{}/../escape.circuit.layout", source_path(root))
            )
            .is_err());
            assert_eq!(
                output_path(root, Path::new("gerber/layer.gbr")).unwrap(),
                root.join("gerber/layer.gbr")
            );
            for path in ["/escape.step", "../escape.step"] {
                assert!(output_path(root, Path::new(path)).is_err());
            }
            #[cfg(windows)]
            assert!(output_path(root, Path::new(r"C:\escape.step")).is_err());
            assert!(physical_path(
                root,
                &format!("{}-other/board.circuit.layout", source_path(root))
            )
            .is_err());
        }
    }

    #[cfg(unix)]
    #[test]
    fn a_write_stays_in_its_folder_and_replaces_whole_files() {
        use std::os::unix::fs::{symlink, PermissionsExt};
        let place = std::env::temp_dir().join(format!("runmat-write-under-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&place);
        let out = place.join("out");
        std::fs::create_dir_all(place.join("other")).unwrap();
        std::fs::write(place.join("keep.step"), "keep").unwrap();
        let names = |dir: &Path| {
            let mut names: Vec<_> = std::fs::read_dir(dir)
                .unwrap()
                .map(|e| e.unwrap().file_name().into_string().unwrap())
                .collect();
            names.sort();
            names
        };

        let file = write_under(&out, Path::new("gerber/a.gbr"), b"one").unwrap();
        assert_eq!(file, out.join("gerber/a.gbr"));
        std::fs::set_permissions(&file, std::fs::Permissions::from_mode(0o600)).unwrap();
        write_under(&out, Path::new("gerber/a.gbr"), b"two").unwrap();
        assert_eq!(std::fs::read(&file).unwrap(), b"two");
        let mode = std::fs::metadata(&file).unwrap().permissions().mode();
        assert_eq!(mode & 0o777, 0o600);
        assert_eq!(names(&out.join("gerber")), ["a.gbr"]);

        symlink("../keep.step", out.join("a.step")).unwrap();
        symlink("../new.step", out.join("b.step")).unwrap();
        symlink("../other", out.join("folder")).unwrap();
        for name in [
            "a.step",
            "b.step",
            "folder/c.step",
            "folder",
            "gerber",
            "a.step/x",
        ] {
            assert!(write_under(&out, Path::new(name), b"x").is_err(), "{name}");
        }
        assert_eq!(std::fs::read(place.join("keep.step")).unwrap(), b"keep");
        assert!(!place.join("new.step").exists());
        assert!(names(&place.join("other")).is_empty());

        // A design file may be a link inside its workspace, not one that leaves it.
        symlink("gerber/a.gbr", out.join("inside.part")).unwrap();
        let source = |name: &str| source_path(&out.join(name));
        write_source(&out, &source("inside.part"), b"three").unwrap();
        assert_eq!(std::fs::read(&file).unwrap(), b"three");
        write_source(&out, &source("new.part"), b"new").unwrap();
        assert!(write_source(&out, &source("a.step"), b"x").is_err());
        assert!(write_source(&out, &source("b.step"), b"x").is_err());
        assert_eq!(std::fs::read(place.join("keep.step")).unwrap(), b"keep");

        // Another name for the same file keeps its content.
        std::fs::hard_link(place.join("keep.step"), out.join("d.step")).unwrap();
        write_under(&out, Path::new("d.step"), b"x").unwrap();
        assert_eq!(std::fs::read(place.join("keep.step")).unwrap(), b"keep");

        // The folder itself may be a link: the person named it.
        symlink("other", place.join("chosen")).unwrap();
        write_under(&place.join("chosen"), Path::new("e.step"), b"x").unwrap();
        assert_eq!(names(&place.join("other")), ["e.step"]);
        std::fs::remove_dir_all(&place).unwrap();
    }

    #[test]
    fn the_workspace_reads_runmat_toml_so_double_slash_paths_resolve() {
        let dir = std::env::temp_dir().join(format!("runmat-root-paths-{}", std::process::id()));
        std::fs::create_dir_all(dir.join("rack")).unwrap();
        std::fs::create_dir_all(dir.join("bracket")).unwrap();
        std::fs::write(dir.join("runmat.toml"), "[package]\nname = \"rack\"\n").unwrap();
        std::fs::write(dir.join("bracket/l_bracket.part"), "part l_bracket {\n}\n").unwrap();
        let assembly = "import { l_bracket } from \"//bracket\"\n\nassembly rack {\n    instance a : l_bracket\n}\n";
        let file = dir.join("rack/rack.assembly");
        std::fs::write(&file, assembly).unwrap();

        let base = super::project_root(&file);
        let files = read_workspace(&base);
        let manifest = source_path(&base.join("runmat.toml"));
        assert!(files.contains_key(&manifest), "{:?}", files.keys());
        let path = source_path(&file);
        let scope = runmat_cad_wasm::runtime::module_scope(&path, assembly, &files);
        let parsed = runmat_cad::syntax::parse_assembly_in(&path, assembly, &scope);
        assert!(parsed.diagnostics.is_empty(), "{:?}", parsed.diagnostics);
        let doc = parsed.document.unwrap();
        assert_eq!(
            doc.occurrences[0].source.definition.file.as_str(),
            source_path(&base.join("bracket/l_bracket.part"))
        );
        // Formatting resolves it the same way and keeps the import as written.
        let formatted = crate::format::format_design(&path, assembly, &files).unwrap();
        assert!(formatted.contains("from \"//bracket\""), "{formatted}");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_file_reads_in_its_projects_workspace() {
        let dir = std::env::temp_dir().join(format!("runmat-project-root-{}", std::process::id()));
        let drawings = dir.join("house/drawings");
        std::fs::create_dir_all(&drawings).unwrap();
        std::fs::write(
            dir.join("house/runmat.toml"),
            "[package]\nname = \"house\"\n",
        )
        .unwrap();
        let drawing = drawings.join("plans.drawing");
        // The project's folder, from a drawing one folder down.
        assert_eq!(super::project_root(&drawing), dir.join("house"));
        // Outside any project: the file's own folder.
        let loose = dir.join("loose/part.part");
        assert_eq!(super::project_root(&loose), dir.join("loose"));
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
