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

mod pattern;
use pattern::{Match, Matcher};

pub(in crate::builtins::table::builtins::tall) struct Options {
    include_subfolders: bool,
    extensions: Extensions,
    match_explicit_files: bool,
    allow_patterns: bool,
    #[cfg(not(target_arch = "wasm32"))]
    file_set: Option<std::sync::Arc<runmat_value::FileSetSource>>,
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
        if let Some(owner) = object
            .parquet_datastore_cursor()
            .filter(|owner| owner.has_supplied_inventory())
        {
            return Ok(Self {
                include_subfolders: false,
                extensions: Extensions::All,
                match_explicit_files: false,
                allow_patterns: false,
                file_set: owner.file_set_inventory().map_err(|_| {
                    error(
                        caller,
                        "RunMat:tall:StaleInput",
                        "the original FileSet inventory is unavailable",
                    )
                })?,
            });
        }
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
            allow_patterns: true,
            file_set: None,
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
            allow_patterns: false,
            #[cfg(not(target_arch = "wasm32"))]
            file_set: None,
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
    #[cfg(not(target_arch = "wasm32"))]
    file_set_position: usize,
}

struct Directory {
    path: PathBuf,
    after: Option<String>,
    entries: std::vec::IntoIter<PinnedEntry>,
    complete: bool,
    matcher: Option<Matcher>,
}

impl Directory {
    fn new(path: PathBuf) -> Self {
        Self {
            path,
            after: None,
            entries: Vec::new().into_iter(),
            complete: false,
            matcher: None,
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
            #[cfg(not(target_arch = "wasm32"))]
            file_set_position: 0,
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
        if let Some(file_set) = &self.options.file_set {
            let stale = || {
                error(
                    caller,
                    "RunMat:tall:StaleInput",
                    "the selected file no longer matches its original FileSet revision or extent",
                )
            };
            let generation = input
                .input_generation()
                .map_err(|cause| filesystem(caller, cause))?;
            if !generation.ptr_eq(&file_set.generation) {
                return Err(stale());
            }
            let Some(selected) = file_set.files.get(self.file_set_position) else {
                return Ok(None);
            };
            let file = input
                .file(&selected.info.filename)
                .await
                .map_err(|cause| filesystem(caller, cause))?;
            let (path, size) = file.metadata().map_err(|cause| filesystem(caller, cause))?;
            let revision = file
                .observed_revision()
                .map_err(|cause| filesystem(caller, cause))?;
            if path != selected.info.filename.as_path()
                || size != selected.info.file_size
                || revision != selected.revision.as_str()
            {
                return Err(stale());
            }
            self.file_set_position += 1;
            return Ok(Some(file));
        }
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
            let (entry, is_location, matcher) = if let Some(directory) = self.directories.last_mut()
            {
                if let Some(entry) = directory.entries.next() {
                    (entry, false, directory.matcher.clone())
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
                if self.options.allow_patterns
                    && location.to_str().is_some_and(|path| path.contains('*'))
                {
                    let (path, matcher) = pattern::parse(location)?;
                    let mut directory = Directory::new(path);
                    directory.matcher = Some(matcher);
                    self.directories.push(directory);
                    continue;
                }
                (
                    input
                        .entry(location)
                        .await
                        .map_err(|err| filesystem("gather", err))?,
                    true,
                    None,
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
            let pattern = match matcher {
                Some(matcher) => match matcher.advance(&path) {
                    Match::Reject => continue,
                    Match::Complete => true,
                    Match::Descend(matcher) => {
                        if matches!(entry.content, PinnedContent::Directory {}) {
                            let mut directory = Directory::new(path);
                            directory.matcher = Some(matcher);
                            self.directories.push(directory);
                        }
                        continue;
                    }
                },
                None => false,
            };
            match entry.content {
                PinnedContent::Directory {}
                    if is_location || pattern || self.options.include_subfolders =>
                {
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
