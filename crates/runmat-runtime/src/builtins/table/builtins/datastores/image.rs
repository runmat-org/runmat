//! `imageDatastore`: file listing, labels, reads and `splitEachLabel`.

use std::path::{Path, PathBuf};

use runmat_macros::runtime_builtin;
use runmat_value::{ObjectInstance, StringArray, Tensor, Value};

use super::{
    call, cell, char_row, derive, fail, feval, permutation, positive, read_failed, table, text,
    Kind,
};
use crate::{context::RuntimeContext, execution::RootedValue, BuiltinResult};

pub(super) const PUBLIC: &[&str] = &[
    "Files",
    "Folders",
    "Labels",
    "AlternateFileSystemRoots",
    "ReadSize",
    "SupportedOutputFormats",
    "DefaultOutputFormat",
    "ReadFcn",
];

const DEFAULT_READ_FCN: &str = "readDatastoreImage";
const FUNCTION: &str = "imageDatastore";

/// File extensions `imread` reads (the `imformats` list).
const IMAGE_EXTENSIONS: &[&str] = &[
    "bmp", "cur", "fts", "fits", "gif", "hdf", "ico", "j2c", "j2k", "jp2", "jpf", "jpx", "jpg",
    "jpeg", "pbm", "pcx", "pgm", "png", "pnm", "ppm", "ras", "tif", "tiff", "xwd",
];
const OUTPUT_FORMATS: &[&str] = &["png", "jpg", "jpeg", "tif", "tiff"];

fn texts(value: &Value, function: &'static str) -> BuiltinResult<Vec<String>> {
    match value {
        Value::Cell(cell) => cell.data().iter().map(|v| text(v, function)).collect(),
        Value::StringArray(array) => array
            .data()
            .iter()
            .map(|element| {
                element
                    .as_str()
                    .map(str::to_owned)
                    .ok_or_else(|| fail(function, "text must not be missing"))
            })
            .collect(),
        other => Ok(vec![text(other, function)?]),
    }
}

pub(super) fn files(object: &ObjectInstance, function: &'static str) -> BuiltinResult<Vec<String>> {
    match object.property("Files") {
        Some(value @ (Value::Cell(_) | Value::StringArray(_))) => texts(value, function),
        Some(Value::CharArray(_)) => Ok(vec![text(object.property("Files").unwrap(), function)?]),
        _ => Err(fail(function, "datastore has no Files")),
    }
}

fn absolute(path: &str) -> PathBuf {
    let expanded = PathBuf::from(
        crate::builtins::common::fs::expand_user_path(path, FUNCTION)
            .unwrap_or_else(|_| path.to_owned()),
    );
    if expanded.is_absolute() {
        expanded
    } else {
        runmat_filesystem::current_dir()
            .map(|cwd| cwd.join(&expanded))
            .unwrap_or(expanded)
    }
}

fn matches_extension(path: &Path, extensions: &Option<Vec<String>>) -> bool {
    let extension = path
        .extension()
        .map(|e| e.to_string_lossy().to_ascii_lowercase())
        .unwrap_or_default();
    match extensions {
        Some(list) => list.iter().any(|wanted| {
            wanted
                .trim_start_matches('.')
                .eq_ignore_ascii_case(&extension)
        }),
        None => IMAGE_EXTENSIONS.contains(&extension.as_str()),
    }
}

fn wildcard(pattern: &str, name: &str) -> bool {
    let parts: Vec<&str> = pattern.split('*').collect();
    if parts.len() == 1 {
        return pattern == name;
    }
    let mut rest = name;
    for (index, part) in parts.iter().enumerate() {
        if index == 0 {
            match rest.strip_prefix(part) {
                Some(tail) => rest = tail,
                None => return false,
            }
        } else if index == parts.len() - 1 {
            return rest.ends_with(part);
        } else {
            match rest.find(part) {
                Some(position) => rest = &rest[position + part.len()..],
                None => return false,
            }
        }
    }
    true
}

async fn walk(
    folder: &Path,
    include: bool,
    pattern: Option<&str>,
    extensions: &Option<Vec<String>>,
    out: &mut Vec<PathBuf>,
) -> BuiltinResult<()> {
    let entries = runmat_filesystem::read_dir_async(folder)
        .await
        .map_err(|error| {
            fail(
                FUNCTION,
                format!("cannot list '{}': {error}", folder.display()),
            )
        })?;
    for entry in entries {
        let path = entry.path().to_path_buf();
        let name = entry.file_name().to_string_lossy().to_string();
        if name.starts_with('.') {
            continue;
        }
        if entry.is_dir() {
            if include {
                Box::pin(walk(&path, include, pattern, extensions, out)).await?;
            }
        } else if pattern.is_none_or(|pattern| wildcard(pattern, &name))
            && matches_extension(&path, extensions)
        {
            out.push(path);
        }
    }
    Ok(())
}

/// Lists the files of each location, in sorted order.
async fn list(
    locations: &[String],
    include: bool,
    extensions: &Option<Vec<String>>,
) -> BuiltinResult<(Vec<String>, Vec<String>)> {
    let mut files = Vec::new();
    let mut folders: Vec<String> = Vec::new();
    for location in locations {
        let path = absolute(location);
        let mut found = Vec::new();
        let name = path
            .file_name()
            .map(|n| n.to_string_lossy().to_string())
            .unwrap_or_default();
        if name.contains('*') {
            let parent = path.parent().map(Path::to_path_buf).unwrap_or_default();
            walk(&parent, include, Some(&name), extensions, &mut found).await?;
            folders.push(parent.to_string_lossy().to_string());
        } else {
            let metadata = runmat_filesystem::metadata_async(&path)
                .await
                .map_err(|_| {
                    fail(
                        FUNCTION,
                        format!("cannot find files or folders matching '{location}'"),
                    )
                })?;
            if metadata.is_dir() {
                walk(&path, include, None, extensions, &mut found).await?;
                folders.push(path.to_string_lossy().to_string());
            } else {
                found.push(path.clone());
                let parent = path
                    .parent()
                    .map(|p| p.to_string_lossy().to_string())
                    .unwrap_or_default();
                if !folders.contains(&parent) {
                    folders.push(parent);
                }
            }
        }
        found.sort();
        files.extend(found.into_iter().map(|p| p.to_string_lossy().to_string()));
    }
    if files.is_empty() {
        return Err(fail(
            FUNCTION,
            "the input folders and files contain no files with image extensions",
        ));
    }
    Ok((files, folders))
}

fn column(texts: &[String]) -> BuiltinResult<Value> {
    cell(texts.iter().map(|t| char_row(t)).collect(), texts.len(), 1)
}

fn parent_name(path: &str) -> String {
    Path::new(path)
        .parent()
        .and_then(Path::file_name)
        .map(|n| n.to_string_lossy().to_string())
        .unwrap_or_default()
}

/// Labels of a categorical `Labels` value: each observation's label and the
/// category list.
pub(super) struct LabelSet {
    pub labels: Vec<Option<String>>,
    pub categories: Vec<String>,
    categorical: bool,
    string: bool,
}

pub(super) fn label_set(value: &Value, function: &'static str) -> BuiltinResult<Option<LabelSet>> {
    match value {
        Value::Object(object)
            if object
                .class_name()
                .is(super::super::super::prelude::CATEGORICAL_CLASS) =>
        {
            Ok(Some(LabelSet {
                labels: super::super::super::containers::categorical_observation_labels(object)?,
                categories: super::super::super::containers::categorical_categories(object)?,
                categorical: true,
                string: false,
            }))
        }
        Value::Cell(cell) if cell.data().is_empty() => Ok(None),
        Value::Cell(_) | Value::StringArray(_) => {
            let labels = texts(value, function)?;
            let mut categories = labels.clone();
            categories.sort();
            categories.dedup();
            Ok(Some(LabelSet {
                labels: labels.into_iter().map(Some).collect(),
                categories,
                categorical: false,
                string: matches!(value, Value::StringArray(_)),
            }))
        }
        Value::Tensor(tensor) if tensor.as_f64_slice().is_some_and(<[f64]>::is_empty) => Ok(None),
        _ => Err(fail(
            function,
            "Labels must be categorical, a cell array of character vectors, or a string array",
        )),
    }
}

impl LabelSet {
    /// The labels of observations `indices` as a column of the same type.
    pub(super) async fn select(
        &self,
        runtime: Option<&RuntimeContext>,
        indices: &[usize],
    ) -> BuiltinResult<Value> {
        let picked: Vec<String> = indices
            .iter()
            .map(|&i| self.labels[i].clone().unwrap_or_default())
            .collect();
        if self.string {
            let len = picked.len();
            return StringArray::new(picked, vec![len, 1])
                .map(Value::StringArray)
                .map_err(|error| fail("datastore", error));
        }
        let data = column(&picked)?;
        if !self.categorical {
            return Ok(data);
        }
        let categories = cell(
            self.categories.iter().map(|c| char_row(c)).collect(),
            1,
            self.categories.len(),
        )?;
        call(runtime, "categorical", &[data, categories]).await
    }
}

fn labels_of(object: &ObjectInstance, function: &'static str) -> BuiltinResult<Option<LabelSet>> {
    match object.property("Labels") {
        Some(value) => label_set(value, function),
        None => Ok(None),
    }
}

#[runtime_builtin(
    name = "imageDatastore",
    context = true,
    binding_variant = "default",
    builtin_path = "crate::builtins::table::builtins::datastores::image"
)]
pub(crate) async fn image_datastore_builtin(
    runtime: Option<RuntimeContext>,
    location: Value,
    rest: crate::call::BuiltinArguments,
) -> BuiltinResult<RootedValue> {
    let rest = rest.view().iter().cloned().collect::<Vec<Value>>();
    if !rest.len().is_multiple_of(2) {
        return Err(fail(
            FUNCTION,
            "name-value arguments must be given in pairs",
        ));
    }
    // A FileSet supplies its selected files as explicit locations; the
    // datastore does not advance it (imageDatastore.html, `location`).
    #[cfg(not(target_arch = "wasm32"))]
    let file_set = crate::builtins::table::builtins::tall::file_set_files(
        runtime.as_ref(),
        &location,
        FUNCTION,
    )?;
    #[cfg(target_arch = "wasm32")]
    let file_set: Option<Vec<String>> = None;
    let from_file_set = file_set.is_some();
    let locations = match file_set {
        Some(files) => files,
        None => texts(&location, FUNCTION)?,
    };
    let mut include = false;
    let mut extensions = None;
    let mut label_source = "none".to_string();
    let mut labels = None;
    let mut read_size = Value::Num(1.0);
    let mut read_fcn = Value::function_handle(DEFAULT_READ_FCN.into());
    let mut roots = cell(Vec::new(), 0, 0)?;
    for pair in rest.chunks_exact(2) {
        let name = text(&pair[0], FUNCTION)?;
        let value = &pair[1];
        match name.to_ascii_lowercase().as_str() {
            "includesubfolders" => {
                include = crate::builtins::deep_learning::logical_scalar(
                    value,
                    FUNCTION,
                    "IncludeSubfolders",
                )?
            }
            "fileextensions" => extensions = Some(texts(value, FUNCTION)?),
            "labelsource" => {
                label_source = text(value, FUNCTION)?.to_ascii_lowercase();
                if label_source != "none" && label_source != "foldernames" {
                    return Err(fail(
                        FUNCTION,
                        "LabelSource must be \"none\" or \"foldernames\"",
                    ));
                }
            }
            "labels" => labels = Some(value.clone()),
            "readsize" => {
                positive(value, FUNCTION, "ReadSize")?;
                read_size = value.clone();
            }
            "readfcn" => {
                if value.callable_instance_key().is_none() {
                    return Err(fail(FUNCTION, "ReadFcn must be a function handle"));
                }
                read_fcn = value.clone();
            }
            "alternatefilesystemroots" => roots = value.clone(),
            _ => return Err(fail(FUNCTION, format!("unknown option '{name}'"))),
        }
    }
    if from_file_set && label_source == "foldernames" {
        return Err(fail(
            FUNCTION,
            "LabelSource is not usable with a FileSet location",
        ));
    }
    let (files, folders) = list(&locations, include, &extensions).await?;
    let labels = match labels {
        Some(labels) => labels,
        None if label_source == "foldernames" => {
            let names: Vec<String> = files.iter().map(|f| parent_name(f)).collect();
            call(runtime.as_ref(), "categorical", &[column(&names)?]).await?
        }
        None => cell(Vec::new(), 0, 0)?,
    };
    if let Some(set) = label_set(&labels, FUNCTION)? {
        if set.labels.len() != files.len() {
            return Err(fail(FUNCTION, "Labels must have one element per file"));
        }
    }
    let formats = StringArray::new(
        OUTPUT_FORMATS.iter().map(|s| s.to_string()).collect(),
        vec![1, OUTPUT_FORMATS.len()],
    )
    .map(Value::StringArray)
    .map_err(|error| fail(FUNCTION, error))?;
    super::allocate(
        runtime.as_ref(),
        Kind::Image,
        vec![
            ("Files", column(&files)?),
            ("Folders", column(&folders)?),
            ("Labels", labels),
            ("AlternateFileSystemRoots", roots),
            ("ReadSize", read_size),
            ("SupportedOutputFormats", formats),
            ("DefaultOutputFormat", Value::string("png".to_string())),
            ("ReadFcn", read_fcn),
        ],
    )
}

#[runtime_builtin(
    name = "readDatastoreImage",
    context = true,
    binding_variant = "default",
    builtin_path = "crate::builtins::table::builtins::datastores::image"
)]
pub(crate) async fn read_datastore_image_builtin(
    runtime: Option<RuntimeContext>,
    filename: Value,
) -> BuiltinResult<Value> {
    call(runtime.as_ref(), "imread", &[filename]).await
}

/// Reads file `index` with `ReadFcn`.
pub(super) async fn read_file(
    runtime: Option<&RuntimeContext>,
    object: &ObjectInstance,
    index: usize,
    function: &'static str,
) -> BuiltinResult<Value> {
    let files = files(object, function)?;
    let file = files
        .get(index)
        .ok_or_else(|| fail(function, "file index exceeds the datastore"))?;
    let read_fcn = object
        .property("ReadFcn")
        .ok_or_else(|| fail(function, "datastore has no ReadFcn"))?;
    let default = matches!(read_fcn, Value::FunctionHandle(handle)
        if handle.to_string().trim_start_matches('@') == DEFAULT_READ_FCN);
    let result = if default {
        call(runtime, "imread", &[char_row(file)]).await
    } else {
        feval(runtime, read_fcn, &[char_row(file)], 1).await
    };
    result.map_err(|error| read_failed(function, format!("cannot read '{file}': {error}")))
}

/// The info struct of a read: `Filename`, `FileSize` and `Label`.
pub(super) async fn info(
    runtime: Option<&RuntimeContext>,
    object: &ObjectInstance,
    range: std::ops::Range<usize>,
    single: bool,
    function: &'static str,
) -> BuiltinResult<Value> {
    let files = files(object, function)?;
    let picked: Vec<String> = files[range.clone()].to_vec();
    let mut sizes = Vec::new();
    for file in &picked {
        sizes.push(
            runmat_filesystem::metadata_async(file)
                .await
                .map(|m| m.len() as f64)
                .unwrap_or(f64::NAN),
        );
    }
    let (filename, size) = if single && picked.len() == 1 {
        (char_row(&picked[0]), Value::Num(sizes[0]))
    } else {
        let len = sizes.len();
        (
            // struct() expands a cell value; wrap the file list so the
            // field holds the whole column.
            cell(vec![column(&picked)?], 1, 1)?,
            Value::Tensor(Tensor::new(sizes, vec![len, 1]).map_err(|e| fail(function, e))?),
        )
    };
    let mut args = vec![char_row("Filename"), filename, char_row("FileSize"), size];
    if let Some(labels) = labels_of(object, function)? {
        let indices: Vec<usize> = range.collect();
        let selected = labels.select(runtime, &indices).await?;
        args.push(char_row("Label"));
        // struct() expands a cell value; wrap the label so the field holds it.
        args.push(cell(vec![selected], 1, 1)?);
    }
    call(runtime, "struct", &args).await
}

/// A new datastore with the files (and labels) `indices`.
pub(super) async fn select(
    runtime: Option<&RuntimeContext>,
    ds: &Value,
    object: &ObjectInstance,
    indices: &[u64],
    function: &'static str,
) -> BuiltinResult<RootedValue> {
    let files = files(object, function)?;
    let indices: Vec<usize> = indices.iter().map(|&i| i as usize).collect();
    let picked: Vec<String> = indices.iter().map(|&i| files[i].clone()).collect();
    let mut changes = vec![("Files", column(&picked)?)];
    if let Some(labels) = labels_of(object, function)? {
        changes.push(("Labels", labels.select(runtime, &indices).await?));
    }
    derive(runtime, ds, changes, function)
}

pub(super) async fn count_each_label(
    runtime: Option<&RuntimeContext>,
    object: &ObjectInstance,
) -> BuiltinResult<Value> {
    const COUNT: &str = "countEachLabel";
    let Some(labels) = labels_of(object, COUNT)? else {
        return Err(fail(COUNT, "the datastore has no labels"));
    };
    let counts: Vec<f64> = labels
        .categories
        .iter()
        .map(|category| {
            labels
                .labels
                .iter()
                .filter(|label| label.as_deref() == Some(category.as_str()))
                .count() as f64
        })
        .collect();
    let categories = LabelSet {
        labels: labels.categories.iter().cloned().map(Some).collect(),
        categories: labels.categories.clone(),
        categorical: labels.categorical,
        string: labels.string,
    };
    let indices: Vec<usize> = (0..categories.labels.len()).collect();
    let label_column = categories.select(runtime, &indices).await?;
    let len = counts.len();
    let count_column =
        Value::Tensor(Tensor::new(counts, vec![len, 1]).map_err(|e| fail(COUNT, e))?);
    table(
        runtime,
        vec![label_column, count_column],
        &["Label", "Count"],
    )
    .await
}

#[runtime_builtin(
    name = "splitEachLabel",
    context = true,
    requested_outputs = true,
    binding_variant = "default",
    builtin_path = "crate::builtins::table::builtins::datastores::image"
)]
pub(crate) async fn split_each_label_builtin(
    runtime: Option<RuntimeContext>,
    requested: Option<usize>,
    ds: Value,
    rest: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    const SPLIT: &str = "splitEachLabel";
    let runtime = runtime.as_ref();
    let (handle, kind) = super::handle(&ds, SPLIT)?;
    if kind != Kind::Image {
        return Err(fail(SPLIT, "splitEachLabel requires an ImageDatastore"));
    }
    let object = super::snapshot(handle, SPLIT)?;
    let args = rest.view().iter().cloned().collect::<Vec<Value>>();
    let mut proportions = Vec::new();
    let mut randomized = false;
    let mut include: Option<Vec<String>> = None;
    let mut exclude: Option<Vec<String>> = None;
    let mut index = 0;
    while index < args.len() {
        let arg = &args[index];
        if matches!(
            arg,
            Value::String(_) | Value::CharArray(_) | Value::StringArray(_)
        ) {
            let name = text(arg, SPLIT)?;
            match name.to_ascii_lowercase().as_str() {
                "randomized" | "randomize" => {
                    randomized = true;
                    index += 1;
                }
                "include" | "exclude" if index + 1 < args.len() => {
                    let set = match label_set(&args[index + 1], SPLIT) {
                        Ok(Some(set)) => set.labels.into_iter().flatten().collect(),
                        _ => texts(&args[index + 1], SPLIT)?,
                    };
                    if name.eq_ignore_ascii_case("include") {
                        include = Some(set);
                    } else {
                        exclude = Some(set);
                    }
                    index += 2;
                }
                _ => return Err(fail(SPLIT, format!("unknown option '{name}'"))),
            }
            continue;
        }
        let p = crate::builtins::deep_learning::numeric_scalar(arg, SPLIT, "proportion")?;
        if !(p > 0.0 && (p < 1.0 || p.fract() == 0.0)) {
            return Err(fail(
                SPLIT,
                "each proportion must be a fraction between 0 and 1 or a positive integer",
            ));
        }
        proportions.push(p);
        index += 1;
    }
    if include.is_some() && exclude.is_some() {
        return Err(fail(SPLIT, "Include and Exclude cannot be used together"));
    }
    if proportions.is_empty() {
        return Err(fail(SPLIT, "a proportion is required"));
    }
    let fractions: f64 = proportions.iter().filter(|p| **p < 1.0).sum();
    if fractions > 1.0 {
        return Err(fail(SPLIT, "the fractions must sum to at most 1"));
    }
    let Some(labels) = labels_of(&object, SPLIT)? else {
        return Err(fail(SPLIT, "the datastore has no labels"));
    };
    let outputs_count = proportions.len() + 1;
    let mut parts: Vec<Vec<usize>> = vec![Vec::new(); outputs_count];
    for category in &labels.categories {
        if include.as_ref().is_some_and(|set| !set.contains(category))
            || exclude.as_ref().is_some_and(|set| set.contains(category))
        {
            continue;
        }
        let mut members: Vec<usize> = labels
            .labels
            .iter()
            .enumerate()
            .filter(|(_, label)| label.as_deref() == Some(category.as_str()))
            .map(|(i, _)| i)
            .collect();
        if randomized {
            let order = permutation(runtime, members.len(), SPLIT).await?;
            members = order.into_iter().map(|i| members[i as usize]).collect();
        }
        let total = members.len();
        let mut start = 0;
        for (slot, &p) in proportions.iter().enumerate() {
            let take = if p < 1.0 {
                (p * total as f64).floor() as usize
            } else {
                p as usize
            };
            if start + take > total {
                return Err(fail(
                    SPLIT,
                    format!("label '{category}' has {total} files, fewer than requested"),
                ));
            }
            parts[slot].extend_from_slice(&members[start..start + take]);
            start += take;
        }
        parts[outputs_count - 1].extend_from_slice(&members[start..]);
    }
    let files = files(&object, SPLIT)?;
    let wanted = requested.unwrap_or(1).max(1).min(outputs_count);
    let mut results = Vec::new();
    for part in parts.into_iter().take(wanted) {
        let picked: Vec<String> = part.iter().map(|&i| files[i].clone()).collect();
        let changes = vec![
            ("Files", column(&picked)?),
            ("Labels", labels.select(runtime, &part).await?),
        ];
        results.push(derive(runtime, &ds, changes, SPLIT)?.value().clone());
    }
    Ok(if results.len() == 1 && requested.unwrap_or(1) <= 1 {
        results.pop().expect("one output")
    } else {
        Value::output_list(results)
    })
}
