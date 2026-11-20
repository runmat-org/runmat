//! Search index for toolbox-local HTML held by the selected RunMat filesystem.
//! This versioned format is distinct from MATLAB's release-specific database.

mod html;
mod selected;
mod toolbox;
mod viewer;
pub use toolbox::{LocalToolboxDocumentation, LocalToolboxKind};
pub use viewer::ToolboxDocumentationResults;
#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests;

use crate::context::RuntimeContext;
use crate::{build_runtime_error, BuiltinResult, RuntimeError};
use runmat_filesystem::AtomicReplaceOutcome;
use serde::{Deserialize, Serialize};
use std::{
    collections::{BTreeMap, BTreeSet},
    io::{self, Write},
    path::Path,
};

pub const INDEX_FILE_NAME: &str = "runmat-helpsearch-v1.json";
const FORMAT: &str = "runmat-local-documentation-index-v1";
const MAX_PAGE_BYTES: usize = 1024 * 1024;
const MAX_HTML_BYTES: usize = 16 * MAX_PAGE_BYTES;
const MAX_INDEX_BYTES: usize = 16 * MAX_PAGE_BYTES;
const MAX_PAGES: usize = 4096;
const MAX_POSTINGS: usize = 256 * 1024;
const MAX_TERM_BYTES: usize = 128;
const MAX_TITLE_BYTES: usize = 16 * 1024;
const MAX_PATH_BYTES: usize = 2048;
const MAX_QUERY_BYTES: usize = 4096;
const MAX_HITS: usize = 50;

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct LocalDocumentationHit {
    /// UTF-8 path relative to the indexed root. Components use `/`.
    pub path: String,
    pub title: String,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Index {
    format: String,
    pages: Vec<LocalDocumentationHit>,
    terms: BTreeMap<String, Vec<usize>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    toolbox: Option<LocalToolboxDocumentation>,
}

impl RuntimeContext {
    /// Index UTF-8 HTML pages below an explicitly selected filesystem root.
    /// Build the complete payload before atomically replacing RunMat's index.
    /// Never rewrite a MATLAB database or open any result in a browser.
    pub async fn build_local_documentation_index(
        &self,
        root: &Path,
    ) -> BuiltinResult<AtomicReplaceOutcome> {
        self.service_ports()
            .require_selected_local_effect(runmat_types::EffectKind::FilesystemWrite)?;
        let selected = selected::Directory::capture(self, root).await?;
        self.build_documentation_index_on(selected, None).await
    }

    /// Stage the documented one-folder, zero-output argument form for a
    /// selected toolbox. The language entry remains unregistered.
    pub async fn build_toolbox_documentation_from_arguments(
        &self,
        arguments: crate::call::FunctionArgumentView<'_>,
        requested_outputs: usize,
    ) -> BuiltinResult<AtomicReplaceOutcome> {
        use runmat_value::Value;
        let (Some(folder @ (Value::String(_) | Value::StringArray(_) | Value::CharArray(_))), 1, 0) =
            (arguments.first(), arguments.len(), requested_outputs)
        else {
            return Err(limit(
                "expected one string scalar or character-vector folder and zero outputs",
            ));
        };
        self.service_ports()
            .require_selected_local_effect(runmat_types::EffectKind::FilesystemWrite)?;
        let allocation = selected::capture_allocation(self)?;
        let folder = crate::call::argument_text::convert_captured(folder, self, &allocation)?;
        let (selected, metadata) = toolbox::resolve(self, allocation, folder.as_str()).await?;
        self.build_documentation_index_on(selected, metadata).await
    }

    async fn build_documentation_index_on(
        &self,
        selected: selected::Directory,
        toolbox: Option<LocalToolboxDocumentation>,
    ) -> BuiltinResult<AtomicReplaceOutcome> {
        selected.require_atomic_replace()?;
        let mut index = Index {
            format: FORMAT.to_owned(),
            pages: Vec::new(),
            terms: BTreeMap::new(),
            toolbox,
        };
        let mut postings = 0;
        let mut remaining_bytes = MAX_HTML_BYTES;
        let mut cooperation = self.cpu_cooperation();
        for (relative, path) in selected.html_sources(self).await? {
            let Some(bytes) = selected
                .read_html(self, &path, remaining_bytes.min(MAX_PAGE_BYTES))
                .await?
            else {
                continue;
            };
            remaining_bytes -= bytes.len();
            if let Some((title, body)) = html::document(&bytes, || {
                selected
                    .check(self)
                    .map_err(|error| io::Error::other(error.to_string()))
            })
            .map_err(failure)?
            {
                if title.len() > MAX_TITLE_BYTES {
                    return Err(limit("the selected HTML title exceeds the index limit"));
                }
                let id = index.pages.len();
                index.pages.push(LocalDocumentationHit {
                    path: relative,
                    title,
                });
                for term in words(&index.pages[id].title).chain(words(&body)) {
                    let hits = index.terms.entry(term).or_default();
                    if hits.last() != Some(&id) {
                        if postings == MAX_POSTINGS {
                            return Err(limit(
                                "local documentation search postings exceed the index limit",
                            ));
                        }
                        hits.push(id);
                        postings += 1;
                    }
                }
            }
            cooperation
                .checkpoint(bytes.len() as u64)
                .await
                .map_err(|error| error.into_runtime_error_in_context(Some(self)))?;
            selected.check(self)?;
        }
        let mut payload = BoundedIndex(Vec::new());
        serde_json::to_writer(&mut payload, &index)
            .map_err(io::Error::other)
            .map_err(failure)?;
        selected.publish(self, &payload.0).await
    }

    /// Find up to 50 local pages containing every query term without changing
    /// the filesystem or navigating to the returned relative paths.
    pub async fn search_local_documentation_index(
        &self,
        root: &Path,
        query: &str,
    ) -> BuiltinResult<Vec<LocalDocumentationHit>> {
        let terms = query_terms(query)?;
        let selected = selected::Directory::capture(self, root).await?;
        self.search_documentation_on(&selected, &terms).await
    }

    async fn search_documentation_on(
        &self,
        selected: &selected::Directory,
        terms: &BTreeSet<String>,
    ) -> BuiltinResult<Vec<LocalDocumentationHit>> {
        if terms.is_empty() {
            return Ok(Vec::new());
        }
        let bytes = selected.load_index(self).await?;
        let index: Index = serde_json::from_slice(&bytes)
            .map_err(io::Error::other)
            .map_err(failure)?;
        index.validate()?;
        let mut lists = Vec::with_capacity(terms.len());
        for term in terms {
            let Some(ids) = index.terms.get(term) else {
                return Ok(Vec::new());
            };
            lists.push(ids);
        }
        lists.sort_by_key(|list| list.len());
        let mut matches = Vec::new();
        for id in lists[0] {
            if lists[1..]
                .iter()
                .all(|others| others.binary_search(id).is_ok())
            {
                matches.push(index.pages[*id].clone());
                if matches.len() == MAX_HITS {
                    break;
                }
            }
        }
        selected.check(self)?;
        Ok(matches)
    }
}

impl Index {
    fn validate(&self) -> BuiltinResult<()> {
        let mut postings = 0;
        if self.format != FORMAT
            || self.pages.len() > MAX_PAGES
            || self
                .toolbox
                .as_ref()
                .is_some_and(|metadata| !metadata.is_valid())
            || self
                .pages
                .windows(2)
                .any(|pair| pair[0].path >= pair[1].path)
            || self.pages.iter().any(|page| {
                page.title.is_empty()
                    || page.title.len() > MAX_TITLE_BYTES
                    || !is_html_page_path(&page.path)
            })
            || self.terms.iter().any(|(term, pages)| {
                postings += pages.len();
                postings > MAX_POSTINGS
                    || words(term).next().as_deref() != Some(term.as_str())
                    || pages.is_empty()
                    || pages.last().is_some_and(|id| *id >= self.pages.len())
                    || pages.windows(2).any(|pair| pair[0] >= pair[1])
            })
        {
            return Err(failure(io::Error::new(
                io::ErrorKind::InvalidData,
                "invalid RunMat local documentation index",
            )));
        }
        Ok(())
    }
}

fn words(text: &str) -> impl Iterator<Item = String> + '_ {
    text.split(|character| !word_character(character))
        .filter_map(normalize_word)
}

fn word_character(character: char) -> bool {
    character.is_alphanumeric() || character == '_'
}

fn normalize_word(word: &str) -> Option<String> {
    if word.is_empty() || word.len() > MAX_TERM_BYTES {
        return None;
    }
    let word = word.to_lowercase();
    (word.len() <= MAX_TERM_BYTES).then_some(word)
}

fn query_terms(query: &str) -> BuiltinResult<BTreeSet<String>> {
    if query.len() > MAX_QUERY_BYTES {
        return Err(limit("local documentation query exceeds the byte limit"));
    }
    Ok(words(query).collect())
}

fn is_html_page_path(path: &str) -> bool {
    if !valid_relative_path(path) {
        return false;
    }
    let mut parts = path.rsplit('/');
    parts.next().is_some_and(selected::is_html) && !parts.any(|dir| dir.starts_with("helpsearch-v"))
}

fn valid_relative_path(path: &str) -> bool {
    path.len() <= MAX_PATH_BYTES && path.split('/').all(valid_component)
}

fn valid_component(name: &str) -> bool {
    !name.is_empty() && name != "." && name != ".." && !name.contains(['/', '\\', ':', '\0'])
}

struct BoundedIndex(Vec<u8>);
impl Write for BoundedIndex {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        if bytes.len() > MAX_INDEX_BYTES - self.0.len() {
            return Err(io::Error::other(
                "local documentation index exceeds the byte limit",
            ));
        }
        self.0.extend_from_slice(bytes);
        Ok(bytes.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

fn limit(message: &'static str) -> RuntimeError {
    failure(io::Error::new(io::ErrorKind::InvalidInput, message))
}

fn failure(error: io::Error) -> RuntimeError {
    build_runtime_error(error.to_string())
        .with_identifier("RunMat:documentationSearch:LocalIndex")
        .with_source(error)
        .build()
}
