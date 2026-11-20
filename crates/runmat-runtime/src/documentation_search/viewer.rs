//! Authorize search and open from the same explicit toolbox folder.

use super::*;
use crate::context::{
    GeneratedWebViewerReport, RuntimeContextLocalId, SelectedWebViewer, WebViewerContent,
    WebViewerOptions, WebViewerRequest,
};
use crate::execution::RootedValueSequence;

const EXCERPT_BYTES: usize = 320;
const EXCERPT_LEAD_BYTES: usize = 80;

/// A bounded result list kept by the application session that searched it.
/// A frontend may display its relative paths and select a row. The list
/// does not act as a filesystem authorization for a later invocation.
pub struct ToolboxDocumentationResults {
    session: RuntimeContextLocalId,
    origin: selected::DirectoryOrigin,
    terms: BTreeSet<String>,
    hits: Vec<LocalDocumentationHit>,
}

impl ToolboxDocumentationResults {
    pub fn hits(&self) -> &[LocalDocumentationHit] {
        &self.hits
    }
}

impl RuntimeContext {
    /// Resolve the explicit toolbox folder through the current session and
    /// return exact relative results suitable for the app's search list.
    /// A result does not grant authority to open an OS path or file URL.
    pub async fn search_toolbox_documentation_index(
        &self,
        folder: &str,
        query: &str,
    ) -> BuiltinResult<ToolboxDocumentationResults> {
        let terms = query_terms(query)?;
        let (selected, _) =
            toolbox::resolve(self, selected::capture_allocation(self)?, folder).await?;
        let hits = self.search_documentation_on(&selected, &terms).await?;
        let origin = selected
            .origin()
            .ok_or_else(|| limit("toolbox root has no search path owner"))?;
        Ok(ToolboxDocumentationResults {
            session: self.local_identity(),
            origin,
            terms,
            hits,
        })
    }

    /// Search an explicitly selected toolbox and open one viewer tab with
    /// expandable excerpts. The report contains only verified text and does
    /// not give the viewer a route to the selected filesystem.
    pub async fn present_toolbox_documentation_search(
        &self,
        folder: &str,
        query: &str,
    ) -> BuiltinResult<()> {
        let terms = query_terms(query)?;
        let presenter = self.documentation_viewer()?;
        let (selected, _) =
            toolbox::resolve(self, selected::capture_allocation(self)?, folder).await?;
        let hits = self.search_documentation_on(&selected, &terms).await?;
        let mut excerpts = Vec::with_capacity(hits.len());
        let mut remaining = MAX_HTML_BYTES;
        let mut cooperation = self.cpu_cooperation();
        for hit in hits {
            let (body, source_bytes) = self
                .read_matching_documentation_page(&selected, &hit, &terms, remaining)
                .await?;
            remaining -= source_bytes;
            excerpts.push((hit, excerpt(&body, &terms)));
            cooperation
                .checkpoint(source_bytes as u64)
                .await
                .map_err(|error| error.into_runtime_error_in_context(Some(self)))?;
        }
        let report = GeneratedWebViewerReport::toolbox_documentation_search(
            query,
            excerpts
                .iter()
                .map(|(hit, body)| (hit.title.as_str(), hit.path.as_str(), body.as_str())),
        )
        .ok_or_else(viewer_size_limit)?;
        self.present_documentation_report(&presenter, &selected, report)
            .await
    }

    /// Open a current result from an explicitly selected toolbox folder as
    /// an inert text snapshot using the existing application HTML Viewer.
    /// The host supplies its selected scope again on every open. The result
    /// is a selector, not a persistent lease or a filesystem capability.
    pub async fn present_toolbox_documentation_result(
        &self,
        folder: &str,
        results: &ToolboxDocumentationResults,
        row: usize,
    ) -> BuiltinResult<()> {
        if results.session != self.local_identity() {
            return Err(unavailable_result());
        }
        let result = results.hits.get(row).ok_or_else(unavailable_result)?;
        let presenter = self.documentation_viewer()?;
        let (selected, _) =
            toolbox::resolve(self, selected::capture_allocation(self)?, folder).await?;
        if !selected.matches_origin(&results.origin) {
            return Err(unavailable_result());
        }
        let hits = self
            .search_documentation_on(&selected, &results.terms)
            .await?;
        let Some(hit) = hits.iter().find(|hit| *hit == result) else {
            return Err(unavailable_result());
        };
        let (body, _) = self
            .read_matching_documentation_page(&selected, hit, &results.terms, MAX_PAGE_BYTES)
            .await?;
        let report = GeneratedWebViewerReport::toolbox_documentation_snapshot(
            hit.title.clone(),
            &hit.path,
            &body,
        )
        .ok_or_else(viewer_size_limit)?;
        self.present_documentation_report(&presenter, &selected, report)
            .await
    }

    fn documentation_viewer(&self) -> BuiltinResult<SelectedWebViewer> {
        self.selected_web_viewer().ok_or_else(|| {
            failure(io::Error::new(
                io::ErrorKind::Unsupported,
                "no application viewer is selected for toolbox documentation",
            ))
        })
    }

    async fn read_matching_documentation_page(
        &self,
        selected: &selected::Directory,
        hit: &LocalDocumentationHit,
        terms: &BTreeSet<String>,
        source_bytes_remaining: usize,
    ) -> BuiltinResult<(String, usize)> {
        // Index validation already checked each component; the opened source
        // still has to be a canonical, ordinary file in the same provider.
        let page = selected.root().join(&hit.path);
        let bytes = selected
            .read_html(self, &page, source_bytes_remaining.min(MAX_PAGE_BYTES))
            .await?
            .ok_or_else(unavailable_result)?;
        let (title, body) = html::document(&bytes, || {
            selected
                .check(self)
                .map_err(|error| io::Error::other(error.to_string()))
        })
        .map_err(failure)?
        .ok_or_else(unavailable_result)?;
        let mut missing_terms = terms.clone();
        for term in words(&title).chain(words(&body)) {
            missing_terms.remove(&term);
            if missing_terms.is_empty() {
                break;
            }
        }
        if title != hit.title || !missing_terms.is_empty() {
            return Err(unavailable_result());
        }
        Ok((body, bytes.len()))
    }

    async fn present_documentation_report(
        &self,
        presenter: &SelectedWebViewer,
        selected: &selected::Directory,
        report: GeneratedWebViewerReport,
    ) -> BuiltinResult<()> {
        selected.check(self)?;
        let request = WebViewerRequest {
            content: WebViewerContent::GeneratedReport(report),
            options: WebViewerOptions {
                new_tab: true,
                hide_address_box: true,
                hide_toolbar: true,
            },
        };
        self.present_to_selected_web_viewer(presenter, request, false, |_, _| {
            selected.check(self)?;
            Ok(RootedValueSequence::empty())
        })
        .await?;
        Ok(())
    }
}

fn unavailable_result() -> RuntimeError {
    limit("documentation result no longer matches the selected index")
}

fn viewer_size_limit() -> RuntimeError {
    limit("documentation report exceeds the application viewer byte limit")
}

fn excerpt(body: &str, terms: &BTreeSet<String>) -> String {
    let mut word_start = 0;
    let mut match_start = 0;
    for (offset, character) in body
        .char_indices()
        .chain(std::iter::once((body.len(), ' ')))
    {
        if word_character(character) {
            continue;
        }
        if normalize_word(&body[word_start..offset]).is_some_and(|word| terms.contains(&word)) {
            match_start = word_start;
            break;
        }
        word_start = offset + character.len_utf8();
    }
    let char_boundary = |mut offset| {
        while !body.is_char_boundary(offset) {
            offset -= 1;
        }
        offset
    };
    let start = char_boundary(match_start.saturating_sub(EXCERPT_LEAD_BYTES));
    let end = char_boundary(body.len().min(start + EXCERPT_BYTES));
    let lead = if start > 0 { "…" } else { "" };
    let trail = if end < body.len() { "…" } else { "" };
    format!("{lead}{}{trail}", body[start..end].trim())
}
