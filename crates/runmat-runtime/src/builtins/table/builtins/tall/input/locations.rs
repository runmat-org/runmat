//! Resolve authored locations using only the original immutable inventory.
//! A folder retains one page per active traversal frame, never a full file list.
use super::{error, filesystem};
use crate::builtins::table::builtins::tall::file_datastore::unsupported;
use crate::context::RuntimeContext;
use crate::BuiltinResult;
use runmat_filesystem::{
    pinned::{PinnedContent, PinnedEntry},
    SelectedPinnedInputView,
};
use runmat_value::{ObjectInstance, Value};
use std::path::{Path, PathBuf};

pub(in crate::builtins::table::builtins::tall) struct Options {
    include_subfolders: bool,
    extensions: Extensions,
    match_explicit_files: bool,
}

enum Extensions {
    All,
    NoExtension,
    Listed(Vec<String>),
}

impl Options {
    #[cfg(not(target_arch = "wasm32"))]
    pub(in crate::builtins::table::builtins::tall) fn parquet(
        object: &ObjectInstance,
        caller: &'static str,
    ) -> BuiltinResult<Self> {
        let include_subfolders = match object.property("IncludeSubfolders") {
            Some(Value::Bool(value)) => *value,
            None => false,
            _ => {
                return Err(error(
                    caller,
                    "RunMat:parquetDatastore:IncludeSubfolders",
                    "the retained IncludeSubfolders option must be a logical scalar",
                ))
            }
        };
        let authored = object.property("FileExtensions");
        let extensions = match authored {
            Some(value) => parse_extensions(value, caller)?,
            None => Extensions::Listed(vec![".parquet".to_owned(), ".parq".to_owned()]),
        };
        Ok(Self {
            include_subfolders,
            extensions,
            match_explicit_files: authored.is_some(),
        })
    }

    pub(in crate::builtins::table::builtins::tall) fn from_descriptor(
        object: &ObjectInstance,
        caller: &'static str,
    ) -> BuiltinResult<Self> {
        let Some(Value::Bool(include_subfolders)) = object.property("IncludeSubfolders") else {
            return Err(unsupported(caller));
        };
        let extension_spec = object
            .property("FileExtensions")
            .ok_or_else(|| unsupported(caller))?;
        let extensions = parse_extensions(extension_spec, caller)?;
        Ok(Self {
            include_subfolders: *include_subfolders,
            extensions,
            match_explicit_files: true,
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

pub(in crate::builtins::table) fn validate_file_extensions(
    value: &Value,
    caller: &'static str,
) -> BuiltinResult<()> {
    parse_extensions(value, caller).map(drop)
}

fn parse_extensions(value: &Value, caller: &'static str) -> BuiltinResult<Extensions> {
    Ok(match value {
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
                            .any(|c| matches!(c, '/' | '\\' | '*' | '?' | '\0'))
                })
            {
                return Err(error(
                    caller,
                    "RunMat:tall:FileExtensions",
                    "expected explicit dot-prefixed file extensions or an empty character vector",
                ));
            }
            Extensions::Listed(extensions)
        }
    })
}

pub(in crate::builtins::table::builtins::tall) struct Cursor<'a> {
    locations: std::slice::Iter<'a, PathBuf>,
    directories: Vec<Directory>,
    options: Options,
    matched: bool,
}

struct Directory {
    path: PathBuf,
    after: Option<String>,
    entries: std::vec::IntoIter<PinnedEntry>,
    complete: bool,
}

impl Directory {
    fn new(path: PathBuf) -> Self {
        Self {
            path,
            after: None,
            entries: Vec::new().into_iter(),
            complete: false,
        }
    }
}

impl<'a> Cursor<'a> {
    pub(in crate::builtins::table::builtins::tall) fn new(
        locations: &'a [PathBuf],
        options: Options,
    ) -> Self {
        Self {
            locations: locations.iter(),
            directories: Vec::new(),
            options,
            matched: false,
        }
    }

    /// Project the next inventory member into the existing selected file
    /// owner. File metadata and data readers share this boundary; a filename
    /// projection alone cannot confer a new input version.
    #[cfg(not(target_arch = "wasm32"))]
    pub(in crate::builtins::table::builtins::tall) async fn next_file<'input>(
        &mut self,
        input: &'input SelectedPinnedInputView,
        runtime: &RuntimeContext,
        caller: &'static str,
    ) -> BuiltinResult<Option<runmat_filesystem::SelectedPinnedFile<'input>>> {
        let Some(path) = self.next(input, runtime).await? else {
            return Ok(None);
        };
        input
            .file(&path)
            .await
            .map(Some)
            .map_err(|cause| filesystem(caller, cause))
    }

    pub(in crate::builtins::table::builtins::tall) async fn next(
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
                    (entry, false)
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
                (
                    input
                        .entry(location)
                        .await
                        .map_err(|err| filesystem("gather", err))?,
                    true,
                )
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
                PinnedContent::File { .. }
                    if (is_location && !self.options.match_explicit_files)
                        || self.options.includes(&path) =>
                {
                    self.matched = true;
                    return Ok(Some(path));
                }
                _ => {}
            }
        }
    }
}
