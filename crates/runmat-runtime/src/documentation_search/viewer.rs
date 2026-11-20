//! Authorize search and open from the same explicit toolbox folder.

use super::*;
use crate::context::{
    GeneratedWebViewerReport, RuntimeContextLocalId, WebViewerContent, WebViewerOptions,
    WebViewerRequest,
};
use crate::execution::RootedValueSequence;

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
        let unavailable = || limit("documentation result no longer matches the selected index");
        if results.session != self.local_identity() {
            return Err(unavailable());
        }
        let result = results.hits.get(row).ok_or_else(unavailable)?;
        let presenter = self.selected_web_viewer().ok_or_else(|| {
            failure(io::Error::new(
                io::ErrorKind::Unsupported,
                "no application viewer is selected for toolbox documentation",
            ))
        })?;
        let (selected, _) =
            toolbox::resolve(self, selected::capture_allocation(self)?, folder).await?;
        if !selected.matches_origin(&results.origin) {
            return Err(unavailable());
        }
        let hits = self
            .search_documentation_on(&selected, &results.terms)
            .await?;
        let Some(hit) = hits.iter().find(|hit| *hit == result) else {
            return Err(unavailable());
        };
        // Index validation already checked each component; the opened source
        // still has to be a canonical, ordinary file in the same provider.
        let page = selected.root().join(&hit.path);
        let bytes = selected
            .read_html(self, &page, MAX_PAGE_BYTES)
            .await?
            .ok_or_else(unavailable)?;
        let (title, body) = html::document(&bytes, || {
            selected
                .check(self)
                .map_err(|error| io::Error::other(error.to_string()))
        })
        .map_err(failure)?
        .ok_or_else(unavailable)?;
        let mut missing_terms = results.terms.clone();
        for term in words(&title).chain(words(&body)) {
            missing_terms.remove(&term);
            if missing_terms.is_empty() {
                break;
            }
        }
        if title != hit.title || !missing_terms.is_empty() {
            return Err(unavailable());
        }
        let report =
            GeneratedWebViewerReport::toolbox_documentation_snapshot(title, &hit.path, &body)
                .ok_or_else(|| {
                    limit("documentation page exceeds the application viewer byte limit")
                })?;
        selected.check(self)?;
        let request = WebViewerRequest {
            content: WebViewerContent::GeneratedReport(report),
            options: WebViewerOptions {
                new_tab: true,
                hide_address_box: true,
                hide_toolbar: true,
            },
        };
        self.present_to_selected_web_viewer(&presenter, request, false, |_, _| {
            selected.check(self)?;
            Ok(RootedValueSequence::empty())
        })
        .await?;
        Ok(())
    }
}
