//! Resolve authored locations using only the original immutable inventory.
//! A folder retains one page per active traversal frame, never a full file list.
use super::{error, filesystem, unsupported};
use crate::context::RuntimeContext;
use crate::BuiltinResult;
use glob::Pattern;
use runmat_filesystem::{
    pinned::{PinnedContent, PinnedEntry},
    SelectedPinnedInputView,
};
use runmat_value::{DeferredFileDatastoreLocation, ObjectInstance, Value};
use std::path::{Path, PathBuf};

/// The documented single-component `*` form, e.g. `measurements/*.csv`.
/// Check the spelling before creating a deferred plan; no inventory access.
pub(super) fn select_location(
    path: &str,
    input: &SelectedPinnedInputView,
) -> BuiltinResult<DeferredFileDatastoreLocation> {
    if path.trim().is_empty() || path.contains("://") {
        return Err(unsupported("tall"));
    }
    let resolve = |path: &Path| {
        let path = input
            .resolve_path(path)
            .map_err(|source| filesystem("tall", source))?;
        if path.to_str().is_none() {
            return Err(unsupported("tall"));
        }
        Ok(path)
    };
    let authored = Path::new(path);
    if !path.contains('*') {
        return resolve(authored).map(DeferredFileDatastoreLocation::Path);
    }
    let (Some(parent), Some(name)) = (
        authored.parent(),
        authored.file_name().and_then(|name| name.to_str()),
    ) else {
        return Err(invalid_wildcard("tall"));
    };
    if path.rsplit(std::path::is_separator).next() != Some(name)
        || parent.to_str().is_none_or(|parent| parent.contains('*'))
        || !name.contains('*')
        || name.contains("**")
    {
        return Err(invalid_wildcard("tall"));
    }
    Ok(DeferredFileDatastoreLocation::TerminalPattern {
        directory: resolve(parent)?,
        name: name.to_owned(),
    })
}

fn invalid_wildcard(caller: &'static str) -> crate::RuntimeError {
    error(
        caller,
        "RunMat:tall:FileDatastoreWildcard",
        "a datastore wildcard must use single '*' wildcards in the final path component",
    )
}

pub(super) struct Options {
    include_subfolders: bool,
    extensions: Extensions,
}

enum Extensions {
    All,
    NoExtension,
    Listed(Vec<String>),
}

impl Options {
    pub(super) fn from_descriptor(
        object: &ObjectInstance,
        caller: &'static str,
    ) -> BuiltinResult<Self> {
        let Some(Value::Bool(include_subfolders)) = object.property("IncludeSubfolders") else {
            return Err(unsupported(caller));
        };
        let extension_spec = object
            .property("FileExtensions")
            .ok_or_else(|| unsupported(caller))?;
        let extensions = match extension_spec {
            Value::StringArray(array) if array.data().is_empty() => Extensions::All,
            Value::CharArray(text) if text.data().is_empty() => Extensions::NoExtension,
            value => {
                let extensions = super::super::super::super::parsing::string_list(value)?;
                if extensions.is_empty()
                    || extensions.iter().any(|extension| {
                        extension.len() < 2
                            || !extension.starts_with('.')
                            || extension
                                .chars()
                                .any(|character| matches!(character, '/' | '\\' | '*' | '?' | '\0'))
                    })
                {
                    return Err(error(caller, "RunMat:tall:FileExtensions",
                        "expected explicit dot-prefixed file extensions or an empty character vector"));
                }
                Extensions::Listed(extensions)
            }
        };
        Ok(Self {
            include_subfolders: *include_subfolders,
            extensions,
        })
    }

    fn includes(&self, path: &Path) -> bool {
        match &self.extensions {
            Extensions::All => true,
            Extensions::NoExtension => path.extension().is_none(),
            Extensions::Listed(list) => path
                .file_name()
                .and_then(|name| name.to_str())
                .is_some_and(|name| list.iter().any(|extension| name.ends_with(extension))),
        }
    }
}

pub(super) struct Cursor<'a> {
    locations: std::slice::Iter<'a, DeferredFileDatastoreLocation>,
    directories: Vec<Directory>,
    options: Options,
    matched: bool,
}

struct Directory {
    path: PathBuf,
    pattern: Option<Pattern>,
    after: Option<String>,
    entries: std::vec::IntoIter<PinnedEntry>,
    complete: bool,
}

impl Directory {
    fn new(path: PathBuf) -> Self {
        Self {
            path,
            pattern: None,
            after: None,
            entries: Vec::new().into_iter(),
            complete: false,
        }
    }

    fn matching(parent: &Path, name: &str) -> BuiltinResult<Self> {
        // FileDatastore documents '*'; preserve other characters literally
        // in the pinned namespace, regardless of the glob library grammar.
        let escaped = name
            .split('*')
            .map(Pattern::escape)
            .collect::<Vec<_>>()
            .join("*");
        let pattern = Pattern::new(&escaped).map_err(|_| invalid_wildcard("gather"))?;
        let mut directory = Self::new(parent.to_owned());
        directory.pattern = Some(pattern);
        Ok(directory)
    }
}

impl<'a> Cursor<'a> {
    pub(super) fn new(locations: &'a [DeferredFileDatastoreLocation], options: Options) -> Self {
        Self {
            locations: locations.iter(),
            directories: Vec::new(),
            options,
            matched: false,
        }
    }

    pub(super) async fn next(
        &mut self,
        input: &SelectedPinnedInputView,
        runtime: &RuntimeContext,
    ) -> BuiltinResult<Option<PathBuf>> {
        let mut cooperation = runtime.cpu_cooperation();
        loop {
            cooperation
                .checkpoint(1)
                .await
                .map_err(|cause| cause.into_runtime_error_in_context(Some(runtime)))?;
            let (entry, is_location) = if let Some(directory) = self.directories.last_mut() {
                if let Some(entry) = directory.entries.next() {
                    if let Some(pattern) = &directory.pattern {
                        let name = Path::new(&entry.path)
                            .file_name()
                            .and_then(|name| name.to_str());
                        if !name.is_some_and(|name| pattern.matches(name)) {
                            continue;
                        }
                        // The reference treats a matched folder exactly like
                        // an explicitly authored folder location.
                        (entry, true)
                    } else {
                        (entry, false)
                    }
                } else if directory.complete {
                    self.directories.pop();
                    continue;
                } else {
                    let page = input
                        .children(&directory.path, directory.after.as_deref())
                        .await
                        .map_err(|err| filesystem("gather", err))?;
                    directory.complete = page.next.is_none();
                    directory.after = page.next;
                    directory.entries = page.entries.into_iter();
                    continue;
                }
            } else if let Some(location) = self.locations.next() {
                match location {
                    DeferredFileDatastoreLocation::Path(path) => (
                        input
                            .entry(path)
                            .await
                            .map_err(|err| filesystem("gather", err))?,
                        true,
                    ),
                    DeferredFileDatastoreLocation::TerminalPattern { directory, name } => {
                        self.directories.push(Directory::matching(directory, name)?);
                        continue;
                    }
                }
            } else if self.matched {
                return Ok(None);
            } else {
                return Err(error(
                    "gather",
                    "RunMat:tall:NoMatchingFiles",
                    "the selected immutable locations contain no matching datastore files",
                ));
            };

            let path = PathBuf::from(entry.path);
            match entry.content {
                PinnedContent::Directory {} if is_location || self.options.include_subfolders => {
                    self.directories.push(Directory::new(path));
                }
                PinnedContent::File { .. } if self.options.includes(&path) => {
                    self.matched = true;
                    return Ok(Some(path));
                }
                _ => {}
            }
        }
    }
}
