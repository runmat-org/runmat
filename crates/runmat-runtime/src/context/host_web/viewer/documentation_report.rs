//! Build a text-only document for the existing selected tab presenter.

use super::{super::MAX_VIEWER_DOCUMENT_BYTES, GeneratedWebViewerReport};

impl GeneratedWebViewerReport {
    pub(crate) fn toolbox_documentation_snapshot(
        title: String,
        relative_path: &str,
        body: &str,
    ) -> Option<Self> {
        let mut html = String::from(
            "<!doctype html><meta charset=utf-8><meta http-equiv=Content-Security-Policy \
             content=\"default-src 'none'; base-uri 'none'; form-action 'none'\"><title>",
        );
        text(&mut html, &title)?;
        append(&mut html, "</title><main><h1>")?;
        text(&mut html, &title)?;
        append(&mut html, "</h1><p>Source: <code>")?;
        text(&mut html, relative_path)?;
        append(&mut html, "</code></p><p>")?;
        text(&mut html, body)?;
        append(&mut html, "</p></main>")?;
        Some(Self { title, html })
    }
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
