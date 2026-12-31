//! MATLAB-compatible `gzip` and `gunzip` file helpers.

use std::path::{Path, PathBuf};
use std::time::Duration;

#[cfg(test)]
use runmat_filesystem as vfs;
use runmat_macros::runtime_builtin;
use runmat_value::{CellArray, CharArray, Value};
use url::Url;

use crate::builtins::common::fs::{expand_user_path, path_to_string};
use crate::builtins::common::shape::effective_rank;
use crate::builtins::io::http::transport::{self, HttpMethod, HttpRequest};
use crate::{build_runtime_error, BuiltinResult, RuntimeError};

const DEFAULT_TIMEOUT: Duration = Duration::from_secs(60);

#[path = "gzip/codec.rs"]
mod codec;
#[path = "gzip/filesystem.rs"]
mod filesystem;

#[cfg(test)]
#[path = "gzip/cooperation_tests.rs"]
mod cooperation_tests;

fn archive_error(name: &str, message: impl Into<String>) -> RuntimeError {
    build_runtime_error(message)
        .with_builtin(name)
        .with_identifier(format!("RunMat:{name}:RuntimeError"))
        .with_gpu_gather_retry(crate::GpuGatherRetry::Never)
        .build()
}

fn archive_error_with_source(
    name: &str,
    message: impl Into<String>,
    source: impl crate::runtime_error::RuntimeErrorSourceBound,
) -> RuntimeError {
    build_runtime_error(message)
        .with_builtin(name)
        .with_identifier(format!("RunMat:{name}:RuntimeError"))
        .with_gpu_gather_retry(crate::GpuGatherRetry::Never)
        .with_source(source)
        .build()
}

pub use runmat_builtins::{
    GUNZIP_DESCRIPTOR, GUNZIP_ERROR_OUTPUTS, GUNZIP_INTEGER_AUDIT, GZIP_DESCRIPTOR,
    GZIP_ERROR_OUTPUTS, GZIP_INTEGER_AUDIT,
};

fn scalar_text(value: &Value, name: &str, arg: &str) -> BuiltinResult<String> {
    match value {
        Value::String(runmat_value::StringElement::Text(text)) => Ok(text.as_str().to_owned()),
        Value::CharArray(array) if array.rows == 1 && effective_rank(&array.shape) <= 2 => {
            crate::builtins::io::utf16::decode_utf16_with_error(array.data(), || {
                archive_error(
                    name,
                    format!("{name}: {arg} must contain valid UTF-16 text"),
                )
            })
        }
        Value::StringArray(array) if array.data().len() == 1 && !array.data()[0].is_missing() => {
            Ok(array.data()[0]
                .text_ref()
                .expect("checked nonmissing scalar string")
                .as_str()
                .to_owned())
        }
        _ => Err(archive_error(
            name,
            format!("{name}: {arg} must be a string scalar or character vector"),
        )),
    }
}

fn path_from_value(value: &Value, name: &str, arg: &str) -> BuiltinResult<PathBuf> {
    let text = scalar_text(value, name, arg)?;
    Ok(PathBuf::from(
        expand_user_path(text.trim(), name).map_err(|err| archive_error(name, err))?,
    ))
}

fn paths_from_value(value: &Value, name: &str, arg: &str) -> BuiltinResult<Vec<PathBuf>> {
    match value {
        Value::StringArray(array) => array
            .data()
            .iter()
            .map(|text| {
                path_from_text(
                    text.as_str().ok_or_else(|| {
                        archive_error(name, format!("{name}: missing string is not a filename"))
                    })?,
                    name,
                )
            })
            .collect(),
        Value::Cell(cell) => cell
            .data()
            .iter()
            .map(|value| path_from_value(value, name, arg))
            .collect(),
        _ => Ok(vec![path_from_value(value, name, arg)?]),
    }
}

fn path_from_text(text: &str, name: &str) -> BuiltinResult<PathBuf> {
    Ok(PathBuf::from(
        expand_user_path(text.trim(), name).map_err(|err| archive_error(name, err))?,
    ))
}

async fn expand_input_paths(
    filesystem: &filesystem::ArchiveFilesystem,
    paths: Vec<PathBuf>,
    name: &str,
) -> BuiltinResult<Vec<PathBuf>> {
    let mut out = Vec::new();
    for path in paths {
        let text = path_to_string(&path);
        if text.contains('*') || text.contains('?') {
            let mut matches: Vec<_> = filesystem
                .matching(&path)
                .await?
                .map_err(|source| {
                    archive_error_with_source(name, format!("{name}: {source}"), source)
                })?
                .into_iter()
                .map(|entry| entry.path)
                .collect();
            // glob's historical ordered results must not depend on a provider's
            // directory iteration order or the traversal's deduplication set.
            matches.sort();
            out.extend(matches);
            continue;
        }
        if filesystem
            .metadata(&path)
            .await?
            .is_ok_and(|meta| meta.is_dir())
        {
            for entry in filesystem.directory(&path).await?.map_err(|source| {
                archive_error_with_source(name, format!("{name}: {source}"), source)
            })? {
                if !entry.metadata.is_dir() {
                    out.push(entry.path);
                }
            }
        } else {
            out.push(path);
        }
    }
    for path in &out {
        gzip_filename(path)?;
    }
    Ok(out)
}

fn gzip_filename(path: &Path) -> BuiltinResult<&str> {
    path.file_name()
        .and_then(|name| name.to_str())
        .ok_or_else(|| archive_error("gzip", "gzip: invalid filename"))
}

fn char_value(text: &str) -> Value {
    Value::CharArray(CharArray::new_row(text))
}

fn cellstr(paths: Vec<PathBuf>, name: &str) -> BuiltinResult<Value> {
    let len = paths.len();
    Ok(Value::Cell(
        CellArray::new(
            paths
                .iter()
                .map(|p| char_value(&path_to_string(p)))
                .collect(),
            len,
            1,
        )
        .map_err(|err| archive_error(name, err))?,
    ))
}

#[runtime_builtin(
    name = "gzip",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::io::archive::gzip"
)]
async fn gzip_builtin(
    context: Option<crate::context::RuntimeContext>,
    args: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    crate::output_count::validate_fixed_outputs(&GZIP_DESCRIPTOR, &GZIP_ERROR_OUTPUTS, "gzip")?;
    if args.is_empty() || args.len() > 2 {
        return Err(archive_error(
            "gzip",
            "gzip: filename and optional output folder are expected",
        ));
    }
    let inputs = paths_from_value(&args[0], "gzip", "filename")?;
    let output_folder = if let Some(value) = args.get(1) {
        Some(path_from_value(value, "gzip", "outputfolder")?)
    } else {
        None
    };
    // Capture only after every public control has been admitted, and before
    // the first suspension or filesystem operation.
    let mut filesystem =
        filesystem::ArchiveFilesystem::capture(codec::Operation::Compress, context.as_ref())?;
    filesystem.checkpoint(0).await?;
    let inputs = expand_input_paths(&filesystem, inputs, "gzip").await?;
    let mut outputs = Vec::with_capacity(inputs.len());
    for input in inputs {
        outputs.push(gzip_one(&mut filesystem, &input, output_folder.as_deref()).await?);
    }
    cellstr(outputs, "gzip")
}

async fn gzip_one(
    filesystem: &mut filesystem::ArchiveFilesystem,
    input: &Path,
    output_folder: Option<&Path>,
) -> BuiltinResult<PathBuf> {
    let filename = gzip_filename(input)?;
    let bytes = filesystem.read(input).await?;
    let compressed = filesystem.transform(&bytes).await?;
    let output = output_folder
        .map(|folder| folder.join(format!("{filename}.gz")))
        .unwrap_or_else(|| input.with_file_name(format!("{filename}.gz")));
    filesystem.checkpoint(0).await?;
    if let Some(parent) = output.parent() {
        filesystem.create_dir_all(parent).await?;
    }
    filesystem.write(&output, &compressed).await?;
    Ok(output)
}

#[runtime_builtin(
    name = "gunzip",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::io::archive::gzip"
)]
async fn gunzip_builtin(
    context: Option<crate::context::RuntimeContext>,
    args: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    crate::output_count::validate_fixed_outputs(
        &GUNZIP_DESCRIPTOR,
        &GUNZIP_ERROR_OUTPUTS,
        "gunzip",
    )?;
    if args.is_empty() || args.len() > 2 {
        return Err(archive_error(
            "gunzip",
            "gunzip: filename and optional output folder are expected",
        ));
    }
    let inputs = gunzip_sources_from_value(&args[0])?;
    let output_folder = if let Some(value) = args.get(1) {
        Some(path_from_value(value, "gunzip", "outputfolder")?)
    } else {
        None
    };
    let mut filesystem =
        filesystem::ArchiveFilesystem::capture(codec::Operation::Decompress, context.as_ref())?;
    filesystem.checkpoint(0).await?;
    let mut outputs = Vec::with_capacity(inputs.len());
    for input in inputs {
        outputs.push(
            extract_gunzip_source(
                &mut filesystem,
                input,
                output_folder.as_deref(),
                context.as_ref(),
            )
            .await?,
        );
    }
    cellstr(outputs, "gunzip")
}

enum GunzipSource {
    Path { path: PathBuf, filename: String },
    Url { url: Url, filename: String },
}

fn gunzip_sources_from_value(value: &Value) -> BuiltinResult<Vec<GunzipSource>> {
    match value {
        Value::StringArray(array) => array
            .data()
            .iter()
            .map(|text| {
                parse_gunzip_source(text.as_str().ok_or_else(|| {
                    archive_error("gunzip", "gunzip: missing string is not a filename")
                })?)
            })
            .collect(),
        Value::Cell(cell) => cell
            .data()
            .iter()
            .map(|value| {
                scalar_text(value, "gunzip", "filename").and_then(|text| parse_gunzip_source(&text))
            })
            .collect(),
        _ => {
            let text = scalar_text(value, "gunzip", "filename")?;
            Ok(vec![parse_gunzip_source(&text)?])
        }
    }
}

fn parse_gunzip_source(text: &str) -> BuiltinResult<GunzipSource> {
    if let Ok(url) = Url::parse(text) {
        if matches!(url.scheme(), "http" | "https") {
            let filename = url
                .path_segments()
                .and_then(|mut segments| segments.next_back())
                .filter(|name| !name.is_empty())
                .unwrap_or("download.gz")
                .to_owned();
            gunzip_output_name(&filename)?;
            return Ok(GunzipSource::Url { url, filename });
        }
    }
    let path = path_from_text(text, "gunzip")?;
    let filename = path
        .file_name()
        .and_then(|name| name.to_str())
        .ok_or_else(|| archive_error("gunzip", "gunzip: invalid filename"))?
        .to_owned();
    gunzip_output_name(&filename)?;
    Ok(GunzipSource::Path { path, filename })
}

async fn extract_gunzip_source(
    filesystem: &mut filesystem::ArchiveFilesystem,
    source: GunzipSource,
    output_folder: Option<&Path>,
    context: Option<&crate::context::RuntimeContext>,
) -> BuiltinResult<PathBuf> {
    match source {
        GunzipSource::Path { path, filename } => {
            gunzip_one(filesystem, &path, &filename, output_folder).await
        }
        GunzipSource::Url { url, filename } => {
            crate::context::outside_effects::admit_network(context, "gunzip")?;
            let response = transport::send_request(
                HttpRequest {
                    url: url.clone(),
                    method: HttpMethod::Get,
                    headers: Vec::new(),
                    body: None,
                    timeout: DEFAULT_TIMEOUT,
                    user_agent: "RunMat gunzip/0.0".to_string(),
                },
                context,
            )
            .await
            .map_err(|err| match err {
                transport::TransportCallError::Transport(err) => {
                    archive_error_with_source("gunzip", err.message_with_prefix("gunzip"), err)
                }
                transport::TransportCallError::Runtime(err) => err,
            })?;
            filesystem.check()?;
            gunzip_bytes(filesystem, &response.body, &filename, output_folder).await
        }
    }
}

async fn gunzip_one(
    filesystem: &mut filesystem::ArchiveFilesystem,
    input: &Path,
    filename: &str,
    output_folder: Option<&Path>,
) -> BuiltinResult<PathBuf> {
    let bytes = filesystem.read(input).await?;
    gunzip_bytes(
        filesystem,
        &bytes,
        filename,
        output_folder.or_else(|| input.parent()),
    )
    .await
}

async fn gunzip_bytes(
    filesystem: &mut filesystem::ArchiveFilesystem,
    bytes: &[u8],
    filename: &str,
    output_folder: Option<&Path>,
) -> BuiltinResult<PathBuf> {
    let output_name = gunzip_output_name(filename)?;
    let decoded = filesystem.transform(bytes).await?;
    let output = output_folder
        .map(|folder| folder.join(output_name))
        .unwrap_or_else(|| PathBuf::from(output_name));
    filesystem.checkpoint(0).await?;
    if let Some(parent) = output.parent() {
        filesystem.create_dir_all(parent).await?;
    }
    filesystem.write(&output, &decoded).await?;
    Ok(output)
}

fn gunzip_output_name(filename: &str) -> BuiltinResult<&str> {
    let output_name = filename.strip_suffix(".gz").unwrap_or(filename);
    if output_name.is_empty()
        || matches!(output_name, "." | "..")
        || output_name.contains(['/', '\\'])
    {
        return Err(archive_error("gunzip", "gunzip: invalid output filename"));
    }
    Ok(output_name)
}

#[cfg(test)]
mod tests;
