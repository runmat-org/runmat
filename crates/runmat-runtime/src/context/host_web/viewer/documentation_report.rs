//! Build display-only documents for the existing selected tab presenter.

use super::{super::MAX_VIEWER_DOCUMENT_BYTES, GeneratedWebViewerReport};

impl GeneratedWebViewerReport {
    pub(crate) fn toolbox_documentation_snapshot(
        title: String,
        relative_path: &str,
        body: &str,
    ) -> Option<Self> {
        let mut html = report_header(&title)?;
        source_text(&mut html, relative_path, body)?;
        append(&mut html, "</main>")?;
        Some(Self { title, html })
    }

    pub(crate) fn toolbox_documentation_search<'a>(
        query: &str,
        results: impl IntoIterator<Item = (&'a str, &'a str, &'a str)>,
    ) -> Option<Self> {
        let title = "Toolbox Documentation Search".to_owned();
        let mut html = report_header(&title)?;
        append(&mut html, "<p>Query: <code>")?;
        text(&mut html, query)?;
        append(&mut html, "</code></p>")?;
        let mut results = results.into_iter().peekable();
        if results.peek().is_none() {
            append(&mut html, "<p>No matching pages.</p>")?;
        }
        // Expand the verified text in place, inside the existing sandbox.
        // These controls never load source paths, URLs or assets.
        for (title, relative_path, excerpt) in results {
            append(&mut html, "<details><summary>")?;
            text(&mut html, title)?;
            append(&mut html, "</summary>")?;
            source_text(&mut html, relative_path, excerpt)?;
            append(&mut html, "</details>")?;
        }
        append(&mut html, "</main>")?;
        Some(Self { title, html })
    }
}

fn report_header(title: &str) -> Option<String> {
    let mut html = String::from(
        "<!doctype html><meta charset=utf-8><meta http-equiv=Content-Security-Policy \
         content=\"default-src 'none'; base-uri 'none'; form-action 'none'\"><title>",
    );
    text(&mut html, title)?;
    append(&mut html, "</title><main><h1>")?;
    text(&mut html, title)?;
    append(&mut html, "</h1>")?;
    Some(html)
}

fn source_text(html: &mut String, relative_path: &str, body: &str) -> Option<()> {
    append(html, "<p>Source: <code>")?;
    text(html, relative_path)?;
    append(html, "</code></p><p>")?;
    text(html, body)?;
    append(html, "</p>")
}

fn text(html: &mut String, text: &str) -> Option<()> {
    let mut start = 0;
    for (offset, ch) in text.char_indices() {
        let escaped = match ch {
            '&' => "&amp;",
            '<' => "&lt;",
            '>' => "&gt;",
            '"' => "&quot;",
            '\'' => "&#39;",
            _ => continue,
        };
        append(html, &text[start..offset])?;
        append(html, escaped)?;
        start = offset + 1;
    }
    append(html, &text[start..])
}

fn append(html: &mut String, text: &str) -> Option<()> {
    if text.len() > MAX_VIEWER_DOCUMENT_BYTES.saturating_sub(html.len()) {
        return None;
    }
    html.push_str(text);
    Some(())
}
