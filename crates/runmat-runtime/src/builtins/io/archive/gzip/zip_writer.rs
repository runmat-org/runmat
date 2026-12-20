//! ZIP creation uses the same provider and cancellation authority as gzip.
use super::*;
use std::collections::BTreeMap;
use std::io::{Cursor, Write};
use std::path::Component;

fn fail(message: impl std::fmt::Display) -> RuntimeError {
    archive_error("zip", format!("zip: {message}"))
}

fn member(path: &Path) -> BuiltinResult<String> {
    let mut parts = vec![];
    for component in path.components() {
        match component {
            Component::CurDir => continue,
            Component::Normal(s) => {
                let text = s.to_str().ok_or_else(|| fail("expected a Unicode path"))?;
                if text.contains(['\\', ':']) {
                    return Err(fail("unsafe archive member name"));
                }
                parts.push(text)
            }
            _ => return Err(fail("expected a relative path without parent components")),
        }
    }
    Ok(parts.join("/"))
}

#[runtime_builtin(
    name = "zip",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::io::archive::gzip"
)]
pub(super) async fn zip_builtin(
    context: Option<crate::context::RuntimeContext>,
    args: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    crate::output_count::validate_fixed_outputs(
        &runmat_builtins::ZIP_DESCRIPTOR,
        &runmat_builtins::ZIP_ERROR_OUTPUTS,
        "zip",
    )?;
    if !(2..=3).contains(&args.len()) {
        return Err(fail(
            "expected archive name, paths and optional root folder",
        ));
    }
    let mut target = path_from_value(&args[0], "zip", "archive name")?;
    if target.file_name().is_none() {
        return Err(fail("expected an archive filename"));
    }
    if !target
        .extension()
        .is_some_and(|s| s.eq_ignore_ascii_case("zip"))
    {
        target.as_mut_os_string().push(".zip");
    }
    let inputs = paths_from_value(&args[1], "zip", "files")?;
    let root = args
        .get(2)
        .map(|v| path_from_value(v, "zip", "root folder"))
        .transpose()?
        .unwrap_or_default();
    let mut fs = filesystem::ArchiveFilesystem::capture_as(
        "zip",
        codec::Operation::Compress,
        context.as_ref(),
    )?;
    fs.checkpoint(0).await?;
    let root = fs.resolved(&root);
    let target = fs.resolved(&target);
    let mut todo = Vec::new();
    for input in inputs {
        if input.as_os_str().is_empty() {
            return Err(fail("empty input path"));
        }
        let absolute = input.is_absolute();
        if !absolute {
            member(&input)?;
        }
        let path = root.join(&input);
        let matches = if path_to_string(&input).contains(['*', '?']) {
            fs.matching(&path)
                .await?
                .map_err(fail)?
                .into_iter()
                .map(|e| e.path)
                .collect()
        } else {
            vec![path]
        };
        for path in matches {
            let name = if absolute {
                PathBuf::from(
                    path.file_name()
                        .ok_or_else(|| fail("expected a file or folder name"))?,
                )
            } else {
                path.strip_prefix(&root).map_err(fail)?.to_owned()
            };
            todo.push((path, name));
        }
    }
    let mut entries = BTreeMap::new();
    while let Some((path, name)) = todo.pop() {
        fs.checkpoint(1).await?;
        if path == target {
            return Err(fail("archive cannot include itself"));
        }
        let meta = fs.entry_metadata(&path).await?;
        if meta.is_symlink() {
            return Err(fail("symbolic links are unsupported"));
        }
        let mut key = member(&name)?;
        if meta.is_dir() {
            for child in fs.directory(&path).await?.map_err(fail)? {
                let leaf = child
                    .path
                    .file_name()
                    .ok_or_else(|| fail("invalid directory entry"))?;
                todo.push((path.join(leaf), name.join(leaf)));
            }
            if key.is_empty() {
                continue;
            }
            key.push('/');
        } else if !meta.is_file() || key.is_empty() {
            return Err(fail("expected an ordinary file"));
        }
        if entries.insert(key, path).is_some() {
            return Err(fail("duplicate archive path"));
        }
    }
    if entries.is_empty() {
        return Err(fail("no matching files"));
    }
    let mut archive = zip::ZipWriter::new(Cursor::new(Vec::new()));
    let options = zip::write::SimpleFileOptions::default()
        .compression_method(zip::CompressionMethod::Deflated);
    let mut paths = Vec::new();
    for (name, path) in entries {
        if name.ends_with('/') {
            archive
                .add_directory(name, zip::write::SimpleFileOptions::default())
                .map_err(fail)?;
        } else {
            let bytes = fs.read(&path).await?;
            archive.start_file(&name, options).map_err(fail)?;
            for chunk in bytes.chunks(65536) {
                archive.write_all(chunk).map_err(fail)?;
                fs.checkpoint(chunk.len() as u64).await?;
            }
            paths.push(PathBuf::from(name));
        }
    }
    let bytes = archive.finish().map_err(fail)?.into_inner();
    let output = cellstr(paths, "zip")?;
    fs.checkpoint(0).await?;
    fs.write(&target, &bytes).await?;
    Ok(output)
}
