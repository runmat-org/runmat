//! Task `Inputs`, `Outputs` and `DisableIncremental`, and the
//! `matlab.buildtool.io.FileCollection` values that hold them.
//!
//! A collection keeps the paths and wildcard patterns it was created from and
//! the plan root folder that relative entries resolve against. `paths` expands
//! the patterns through the selected filesystem when it is called, so a
//! collection always reports the files that exist at that moment.

use super::{fields, invalid, string_row, RuntimeContext};
use crate::execution::RootedValue;
use crate::BuiltinResult;
use runmat_types::StaticClassIdentity;
use runmat_value::Value;
use std::path::{Component, Path, PathBuf};

pub(super) const FILES: StaticClassIdentity = runmat_types::standard::BUILD_FILE_COLLECTION;
pub(super) const PATTERNS: &str = "Patterns";
pub(super) const ROOT: &str = "RootFolder";

/// The incremental-build declaration of one task. Patterns are kept as
/// written; relative patterns resolve against the plan root folder.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct BuildTaskIncremental {
    pub inputs: Vec<String>,
    pub outputs: Vec<String>,
    pub disabled: bool,
}

impl BuildTaskIncremental {
    /// A task takes part in up-to-date checks only when it declares inputs
    /// or outputs and has not disabled incremental builds.
    pub fn participates(&self) -> bool {
        !self.disabled && (!self.inputs.is_empty() || !self.outputs.is_empty())
    }
}

pub(super) const FILE: StaticClassIdentity = runmat_types::standard::BUILD_FILE;
pub(super) const GLOB: StaticClassIdentity = runmat_types::standard::BUILD_GLOB;
const FAMILY: runmat_value::BuiltinObjectArrayFamily =
    runmat_value::BuiltinObjectArrayFamily::BuildFileCollection;

/// Build a FileCollection value from patterns and the root folder they
/// resolve against (empty for a collection created outside a plan). Each
/// path is one element, as in MATLAB: a `File` for a file or folder path and
/// a `Glob` for a `*`/`**` pattern. One path gives a scalar; any other count
/// gives a row (`1×0` FileCollection when there are none).
pub(super) fn file_collection(
    runtime: &RuntimeContext,
    root: &str,
    patterns: &[String],
) -> BuiltinResult<RootedValue> {
    let element = |pattern: &str| {
        let class = if pattern.contains('*') { GLOB } else { FILE };
        fields(
            runtime,
            class,
            &[
                (PATTERNS, string_row(&[pattern])?),
                (ROOT, Value::string(root)),
            ],
        )
    };
    if let [one] = patterns {
        return element(one);
    }
    let elements = patterns
        .iter()
        .map(|pattern| element(pattern))
        .collect::<BuiltinResult<Vec<_>>>()?;
    let class = FAMILY
        .common_class(elements.iter().map(|element| Some(element.value())))
        .ok_or_else(|| invalid("a FileCollection element has an unknown class"))?;
    let mut array = crate::execution::object_array::ObjectArrayConstruction::new(
        Some(runtime),
        crate::execution::object_array::Class::BuiltinFamily(FAMILY, class),
        elements.len(),
        &[1, elements.len()],
        std::iter::empty(),
        true,
    )?;
    for element in &elements {
        array.push(element.value().clone())?;
    }
    array.finish()
}

/// Whether a value is a FileCollection scalar or array (File, Glob or a
/// heterogeneous FileCollection array).
pub(crate) fn is_file_collection(value: &Value) -> bool {
    match value {
        Value::Object(object) => object.class_name().is(FILES) || FAMILY.leaf(value).is_some(),
        Value::ObjectArray(array) => {
            array.class_name().is(FILES) || FAMILY.leaf_class(array.class_name()).is_some()
        }
        _ => false,
    }
}

/// The patterns (as written) and root folder of each element of a
/// FileCollection value.
pub(crate) fn collection_elements(value: &Value) -> Option<Vec<(Vec<String>, String)>> {
    let element = |value: &Value| -> Option<(Vec<String>, String)> {
        let Value::Object(object) = value else {
            return None;
        };
        let patterns =
            super::decode_task_names(object.property(PATTERNS)?, "FileCollection").ok()?;
        let root = match object.property(ROOT) {
            Some(Value::String(text)) => text.as_str().unwrap_or_default().to_owned(),
            _ => String::new(),
        };
        Some((patterns, root))
    };
    if !is_file_collection(value) {
        return None;
    }
    match value {
        Value::ObjectArray(array) => array.data().iter().map(element).collect(),
        other => element(other).map(|one| vec![one]),
    }
}

/// The patterns and the one root folder of a collection. Elements with
/// different roots come back as absolute patterns with an empty root.
pub(crate) fn collection_patterns_and_root(value: &Value) -> Option<(Vec<String>, String)> {
    let elements = collection_elements(value)?;
    let root = elements
        .first()
        .map(|(_, root)| root.clone())
        .unwrap_or_default();
    if elements.iter().all(|(_, other)| *other == root) {
        return Some((
            elements
                .into_iter()
                .flat_map(|(patterns, _)| patterns)
                .collect(),
            root,
        ));
    }
    Some((
        elements
            .iter()
            .flat_map(|(patterns, root)| {
                patterns
                    .iter()
                    .map(|pattern| absolute_pattern(root, pattern))
            })
            .collect(),
        String::new(),
    ))
}

/// Decode an `Inputs`/`Outputs` value: a string array, character vector,
/// cell array of character vectors, or a FileCollection. Entries of a
/// collection that carries a root folder come back as absolute patterns.
pub(crate) fn decode_file_patterns(value: &Value, property: &str) -> BuiltinResult<Vec<String>> {
    if is_file_collection(value) {
        let elements =
            collection_elements(value).ok_or_else(|| invalid("FileCollection has no patterns"))?;
        return Ok(elements
            .iter()
            .flat_map(|(patterns, root)| {
                patterns
                    .iter()
                    .map(|pattern| absolute_pattern(root, pattern))
            })
            .collect());
    }
    if let Value::StringArray(array) = value {
        if array.data().is_empty() {
            return Ok(Vec::new());
        }
    }
    if let Value::Cell(cell) = value {
        if cell.data().is_empty() {
            return Ok(Vec::new());
        }
    }
    if matches!(value, Value::Tensor(tensor) if tensor.is_empty()) {
        return Ok(Vec::new());
    }
    let patterns = super::decode_task_names(value, property).map_err(|_| {
        crate::build_runtime_error(format!(
            "{property} must be a string array, character vector, cell array of character vectors, or matlab.buildtool.io.FileCollection"
        ))
        .with_identifier("RunMat:buildplan:InvalidFileCollection")
        .build()
    })?;
    if patterns.iter().any(String::is_empty) {
        return Err(
            crate::build_runtime_error(format!("{property} cannot contain an empty path"))
                .with_identifier("RunMat:buildplan:InvalidFileCollection")
                .build(),
        );
    }
    Ok(patterns)
}

/// Decode `DisableIncremental`: a logical or numeric scalar.
pub(crate) fn decode_disable_incremental(value: &Value) -> BuiltinResult<bool> {
    match value {
        Value::Bool(flag) => Ok(*flag),
        Value::Num(number) if *number == 0.0 || *number == 1.0 => Ok(*number != 0.0),
        Value::LogicalArray(array) if array.data.len() == 1 => Ok(array.data[0] != 0),
        _ => Err(
            crate::build_runtime_error("DisableIncremental must be a logical scalar")
                .with_identifier("RunMat:buildplan:InvalidDisableIncremental")
                .build(),
        ),
    }
}

fn absolute_pattern(root: &str, pattern: &str) -> String {
    if root.is_empty() || Path::new(pattern).is_absolute() {
        pattern.to_owned()
    } else {
        Path::new(root).join(pattern).to_string_lossy().into_owned()
    }
}

fn has_wildcard(segment: &str) -> bool {
    segment.contains('*') || segment.contains('?')
}

/// Match one path segment against a `*`/`?` wildcard segment.
fn segment_matches(pattern: &[char], name: &[char]) -> bool {
    match (pattern.first(), name.first()) {
        (None, None) => true,
        (Some('*'), _) => {
            segment_matches(&pattern[1..], name)
                || (!name.is_empty() && segment_matches(pattern, &name[1..]))
        }
        (Some('?'), Some(_)) => segment_matches(&pattern[1..], &name[1..]),
        (Some(p), Some(n)) if p == n => segment_matches(&pattern[1..], &name[1..]),
        _ => false,
    }
}

/// Expand paths and wildcard patterns (`*` and `?` within one name, `**`
/// for any number of folders) against the selected filesystem. A path
/// without wildcards is returned as given, whether or not it exists. The
/// result is sorted and has no duplicates.
pub async fn expand_file_patterns(root: &Path, patterns: &[String]) -> Vec<PathBuf> {
    let mut found = Vec::new();
    for pattern in patterns {
        let full = if Path::new(pattern).is_absolute() || root.as_os_str().is_empty() {
            PathBuf::from(pattern)
        } else {
            root.join(pattern)
        };
        // The drive, share or verbatim prefix and the root are the anchor of
        // the search, never pattern segments: the `?` of a Windows verbatim
        // `\\?\` prefix is not a wildcard.
        let mut anchor = PathBuf::new();
        let mut components = full.components().peekable();
        while let Some(component @ (Component::Prefix(_) | Component::RootDir)) =
            components.peek().copied()
        {
            anchor.push(component);
            components.next();
        }
        let relative = components.collect::<PathBuf>();
        let text = relative.to_string_lossy().into_owned();
        let segments = text
            .split(['/', '\\'])
            .filter(|segment| !segment.is_empty())
            .collect::<Vec<_>>();
        let Some(first_wild) = segments.iter().position(|segment| has_wildcard(segment)) else {
            found.push(full);
            continue;
        };
        let mut base = anchor;
        for segment in &segments[..first_wild] {
            base.push(segment);
        }
        let rest = segments[first_wild..]
            .iter()
            .map(|segment| (*segment).to_owned())
            .collect::<Vec<_>>();
        expand_from(base, &rest, &mut found).await;
    }
    found.sort();
    found.dedup();
    found
}

async fn expand_from(base: PathBuf, rest: &[String], found: &mut Vec<PathBuf>) {
    let mut stack = vec![(base, 0usize)];
    while let Some((folder, index)) = stack.pop() {
        let Some(segment) = rest.get(index) else {
            found.push(folder);
            continue;
        };
        if segment == "**" {
            // Zero folders, then every subfolder at any depth.
            stack.push((folder.clone(), index + 1));
            if let Ok(entries) = runmat_filesystem::read_dir_async(&folder).await {
                for entry in entries {
                    if entry.is_dir() {
                        stack.push((entry.path().to_path_buf(), index));
                    }
                }
            }
            continue;
        }
        let pattern = segment.chars().collect::<Vec<_>>();
        let Ok(entries) = runmat_filesystem::read_dir_async(&folder).await else {
            continue;
        };
        let last = index + 1 == rest.len();
        for entry in entries {
            let name = entry
                .file_name()
                .to_string_lossy()
                .chars()
                .collect::<Vec<_>>();
            if !segment_matches(&pattern, &name) {
                continue;
            }
            if last || entry.is_dir() {
                stack.push((entry.path().to_path_buf(), index + 1));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wildcard_segments_match_names() {
        let matches = |pattern: &str, name: &str| {
            segment_matches(
                &pattern.chars().collect::<Vec<_>>(),
                &name.chars().collect::<Vec<_>>(),
            )
        };
        assert!(matches("*.m", "a.m"));
        assert!(matches("*.m", ".m"));
        assert!(!matches("*.m", "a.p"));
        assert!(matches("a?c*", "abcde"));
        assert!(!matches("a?c", "ac"));
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn wildcards_expand_under_a_canonical_root() {
        // On Windows a canonical root has the verbatim `\\?\` prefix; its
        // `?` must not act as a wildcard.
        let folder = tempfile::tempdir().unwrap();
        let root = std::fs::canonicalize(folder.path()).unwrap();
        std::fs::create_dir_all(root.join("src").join("sub")).unwrap();
        for name in ["a.txt", "b.txt", "c.m"] {
            std::fs::write(root.join("src").join(name), "x").unwrap();
        }
        std::fs::write(root.join("src").join("sub").join("d.txt"), "x").unwrap();
        let expand = |pattern: &str| {
            futures::executor::block_on(expand_file_patterns(&root, &[pattern.to_owned()]))
        };
        assert_eq!(
            expand("src/*.txt"),
            [
                root.join("src").join("a.txt"),
                root.join("src").join("b.txt")
            ]
        );
        assert_eq!(
            expand("src/**/*.txt"),
            [
                root.join("src").join("a.txt"),
                root.join("src").join("b.txt"),
                root.join("src").join("sub").join("d.txt"),
            ]
        );
        assert_eq!(expand("src/c.m"), [root.join("src").join("c.m")]);
    }

    #[test]
    fn participation_needs_paths_and_no_opt_out() {
        let mut declared = BuildTaskIncremental::default();
        assert!(!declared.participates());
        declared.outputs.push("out.txt".into());
        assert!(declared.participates());
        declared.disabled = true;
        assert!(!declared.participates());
    }
}
