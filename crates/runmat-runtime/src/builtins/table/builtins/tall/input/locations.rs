//! Resolve authored locations using only the original immutable inventory.
//! A folder retains one page per active traversal frame, never a full file list.
use super::FileInput;
use super::{error, filesystem};
use crate::builtins::table::builtins::tall::file_datastore::unsupported;
use crate::context::RuntimeContext;
use crate::BuiltinResult;
use runmat_filesystem::{
    pinned::{PinnedContent, PinnedEntry},
    SelectedPinnedInputView,
};
use runmat_value::{DeferredFileDatastoreLocation, ObjectInstance, Value};
use std::path::{Path, PathBuf};

struct ListingEntry {
    path: PathBuf,
    directory: bool,
}

impl From<PinnedEntry> for ListingEntry {
    fn from(entry: PinnedEntry) -> Self {
        Self {
            path: entry.path.into(),
            directory: matches!(entry.content, PinnedContent::Directory {}),
        }
    }
}

pub(in crate::builtins::table::builtins::tall) enum Listing<'a> {
    Pinned(&'a SelectedPinnedInputView),
    Live(&'a runmat_filesystem::LiveDatastoreScope),
}

impl<'a> From<&'a FileInput> for Listing<'a> {
    fn from(value: &'a FileInput) -> Self {
        match value {
            FileInput::Live(scope) => Self::Live(scope),
            FileInput::Pinned(scope) => Self::Pinned(scope),
        }
    }
}

impl Listing<'_> {
    async fn entry(&self, path: &Path) -> std::io::Result<ListingEntry> {
        match self {
            Self::Pinned(view) => view.entry(path).await.map(Into::into),
            Self::Live(scope) => {
                let path = scope.resolve_path(path)?;
                let metadata = scope
                    .run_readonly(runmat_filesystem::metadata_async(&path))
                    .await??;
                if !metadata.is_file() && !metadata.is_dir() {
                    return Err(std::io::Error::new(
                        std::io::ErrorKind::InvalidInput,
                        "expected a regular file or directory",
                    ));
                }
                Ok(ListingEntry {
                    path,
                    directory: metadata.is_dir(),
                })
            }
        }
    }

    async fn children(
        &self,
        path: &Path,
        after: Option<&str>,
    ) -> std::io::Result<(Vec<ListingEntry>, Option<String>)> {
        match self {
            Self::Pinned(view) => {
                let page = view.children(path, after).await?;
                Ok((
                    page.entries.into_iter().map(Into::into).collect(),
                    page.next,
                ))
            }
            Self::Live(scope) => {
                let path = scope.resolve_path(path)?;
                let files = scope
                    .run_readonly(runmat_filesystem::read_dir_async(&path))
                    .await??;
                // Never descend through directory symlinks. A live provider
                // has no guaranteed enumeration order.
                let mut entries = files
                    .into_iter()
                    .filter(|file| {
                        matches!(
                            file.file_type(),
                            runmat_filesystem::FsFileType::File
                                | runmat_filesystem::FsFileType::Directory
                        )
                    })
                    .map(|file| ListingEntry {
                        path: file.path().to_owned(),
                        directory: file.is_dir(),
                    })
                    .collect::<Vec<_>>();
                entries.sort_by(|a, b| a.path.cmp(&b.path));
                Ok((entries, None))
            }
        }
    }
}

mod pattern;
use pattern::{Match, Matcher};

pub(in crate::builtins::table::builtins::tall) struct Options {
    include_subfolders: bool,
    extensions: Extensions,
    match_explicit_files: bool,
    allow_patterns: bool,
    file_set: Option<std::sync::Arc<runmat_value::FileSetSource>>,
}

enum Extensions {
    All,
    NoExtension,
    Listed(Vec<String>),
}

impl Options {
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
        if object.is_class(runmat_builtins::TEXT_DATASTORE_CLASS) {
            return Ok(Self {
                include_subfolders: *include_subfolders,
                extensions: Extensions::Listed(vec![
                    ".csv".into(),
                    ".txt".into(),
                    ".tsv".into(),
                    ".dat".into(),
                ]),
                match_explicit_files: false,
                allow_patterns: true,
                file_set: None,
            });
        }
        let extension_spec = object
            .property("FileExtensions")
            .ok_or_else(|| unsupported(caller))?;
        let extensions = parse_extensions(extension_spec, caller)?;
        Ok(Self {
            include_subfolders: *include_subfolders,
            extensions,
            match_explicit_files: true,
            allow_patterns: false,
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
    locations: Locations<'a>,
    directories: Vec<Directory>,
    options: Options,
    matched: bool,
    file_set_position: usize,
}

enum Locations<'a> {
    Paths(std::slice::Iter<'a, PathBuf>),
    FileDatastore(std::slice::Iter<'a, DeferredFileDatastoreLocation>),
}

enum Location<'a> {
    Path(&'a Path),
    Pattern(PathBuf, Matcher),
}

impl<'a> Locations<'a> {
    fn next(&mut self, allow_patterns: bool) -> BuiltinResult<Option<Location<'a>>> {
        Ok(match self {
            Self::Paths(paths) => match paths.next() {
                Some(path) if allow_patterns && path.to_str().is_some_and(|p| p.contains('*')) => {
                    let (directory, matcher) = pattern::parse(path)?;
                    Some(Location::Pattern(directory, matcher))
                }
                path => path.map(|path| Location::Path(path.as_path())),
            },
            Self::FileDatastore(locations) => match locations.next() {
                Some(DeferredFileDatastoreLocation::Path(path)) => Some(Location::Path(path)),
                Some(DeferredFileDatastoreLocation::TerminalPattern { directory, name }) => Some(
                    Location::Pattern(directory.clone(), pattern::terminal(name)?),
                ),
                None => None,
            },
        })
    }
}

/// Validate the FileDatastore terminal-star grammar before a plan is
/// retained. Directory enumeration is deferred to the shared input cursor.
pub(super) fn select_file_location(
    path: &str,
    input: &FileInput,
) -> BuiltinResult<DeferredFileDatastoreLocation> {
    if path.trim().is_empty() {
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
    let invalid = || pattern::invalid_terminal("tall");
    let (Some(parent), Some(name)) = (
        authored.parent(),
        authored.file_name().and_then(|name| name.to_str()),
    ) else {
        return Err(invalid());
    };
    if path.rsplit(std::path::is_separator).next() != Some(name)
        || parent.to_str().is_none_or(|parent| parent.contains('*'))
        || !name.contains('*')
        || name.contains("**")
    {
        return Err(invalid());
    }
    Ok(DeferredFileDatastoreLocation::TerminalPattern {
        directory: resolve(parent)?,
        name: name.to_owned(),
    })
}

struct Directory {
    path: PathBuf,
    after: Option<String>,
    entries: std::vec::IntoIter<ListingEntry>,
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
        Self::with_locations(Locations::Paths(locations.iter()), options)
    }

    pub(in crate::builtins::table::builtins::tall) fn file_datastore(
        locations: &'a [DeferredFileDatastoreLocation],
        options: Options,
    ) -> Self {
        Self::with_locations(Locations::FileDatastore(locations.iter()), options)
    }

    fn with_locations(locations: Locations<'a>, options: Options) -> Self {
        Self {
            locations,
            directories: Vec::new(),
            options,
            matched: false,
            file_set_position: 0,
        }
    }

    /// Project the next inventory member into the existing selected file
    /// owner. File metadata and data readers share this boundary; a filename
    /// projection alone cannot confer a new input version.
    pub(in crate::builtins::table::builtins::tall) async fn next_file<'input>(
        &mut self,
        input: &'input FileInput,
        runtime: &RuntimeContext,
        caller: &'static str,
    ) -> BuiltinResult<Option<crate::builtins::table::import::DatastoreFile<'input>>> {
        if let Some(file_set) = &self.options.file_set {
            let stale = || {
                error(
                    caller,
                    "RunMat:tall:StaleInput",
                    "the selected file no longer matches its original FileSet revision or extent",
                )
            };
            let FileInput::Pinned(input) = input else {
                return Err(stale());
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
            return Ok(Some(crate::builtins::table::import::DatastoreFile::Pinned(
                file,
            )));
        }
        let Some(path) = self.next(input.into(), runtime).await? else {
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
        input: Listing<'_>,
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
                    let (entries, next) = input
                        .children(&directory.path, directory.after.as_deref())
                        .await
                        .map_err(|err| filesystem("gather", err))?;
                    directory.complete = next.is_none();
                    directory.after = next;
                    directory.entries = entries.into_iter();
                    continue;
                }
            } else if let Some(location) = self.locations.next(self.options.allow_patterns)? {
                match location {
                    Location::Path(path) => (
                        input
                            .entry(path)
                            .await
                            .map_err(|err| filesystem("gather", err))?,
                        true,
                        None,
                    ),
                    Location::Pattern(path, matcher) => {
                        let mut directory = Directory::new(path);
                        directory.matcher = Some(matcher);
                        self.directories.push(directory);
                        continue;
                    }
                }
            } else if self.matched {
                return Ok(None);
            } else {
                return Err(error(
                    "gather",
                    "RunMat:tall:NoMatchingFiles",
                    "the selected locations contain no matching datastore files",
                ));
            };

            let path = entry.path;
            let pattern = match matcher {
                Some(matcher) => match matcher.advance(&path) {
                    Match::Reject => continue,
                    Match::Complete => true,
                    Match::Descend(matcher) => {
                        if entry.directory {
                            let mut directory = Directory::new(path);
                            directory.matcher = Some(matcher);
                            self.directories.push(directory);
                        }
                        continue;
                    }
                },
                None => false,
            };
            match entry.directory {
                true if is_location || pattern || self.options.include_subfolders => {
                    self.directories.push(Directory::new(path));
                }
                false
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
