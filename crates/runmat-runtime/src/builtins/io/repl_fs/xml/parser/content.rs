//! One ordered semantic content store for an XML element. Public lightweight
//! ObjectInstance fields are projections, not an alternate parser authority.

use super::*;

#[derive(Clone, Debug)]
pub(super) enum XmlContent {
    Text(String),
    Element(XmlNode),
    Comment(String),
    ProcessingInstruction { target: String, content: String },
}

impl XmlNode {
    pub(super) fn push_content(&mut self, item: XmlContent) -> BuiltinResult<()> {
        self.content.try_reserve(1).map_err(|error| {
            build_runtime_error("xmlread: cannot reserve ordered XML content")
                .with_builtin("xmlread")
                .with_source(error)
                .build()
        })?;
        self.content.push(item);
        Ok(())
    }

    pub(super) fn text_run(&mut self) -> BuiltinResult<&mut String> {
        if !matches!(self.content.last(), Some(XmlContent::Text(_))) {
            self.push_content(XmlContent::Text(String::new()))?;
        }
        match self.content.last_mut() {
            Some(XmlContent::Text(text)) => Ok(text),
            _ => unreachable!("the new content item is a text run"),
        }
    }

    /// The legacy public TextContent/readstruct view contains direct text,
    /// but the ordered content remains the sole internal source of that view.
    pub(super) async fn direct_text(
        &self,
        cooperation: &mut XmlCooperation,
    ) -> BuiltinResult<String> {
        let mut out = String::new();
        for item in &self.content {
            // Even empty text, child elements, comments, and instructions
            // have per-item projection work. A document can contain many of
            // them without any large payload to charge below.
            cooperation.completed(1).await?;
            let text = match item {
                XmlContent::Text(text) => text,
                // The legacy text view discards these ordered nodes. Their
                // payloads still belong to this source and are observed at
                // the projection checkpoint; no second text cache is kept.
                XmlContent::Comment(comment) => {
                    cooperation.completed(comment.len()).await?;
                    continue;
                }
                XmlContent::ProcessingInstruction { target, content } => {
                    cooperation.completed(target.len() + content.len()).await?;
                    continue;
                }
                XmlContent::Element(_) => continue,
            };
            let mut position = 0;
            while position < text.len() {
                let mut end = position.saturating_add(4096).min(text.len());
                while !text.is_char_boundary(end) {
                    end -= 1;
                }
                out.try_reserve(end - position).map_err(|error| {
                    build_runtime_error("xmlread: cannot reserve XML text projection")
                        .with_builtin("xmlread")
                        .with_source(error)
                        .build()
                })?;
                out.push_str(&text[position..end]);
                cooperation.completed(end - position).await?;
                position = end;
            }
        }
        Ok(out)
    }

    pub(super) async fn has_element(
        &self,
        cooperation: &mut XmlCooperation,
    ) -> BuiltinResult<bool> {
        for item in &self.content {
            cooperation.completed(1).await?;
            if matches!(item, XmlContent::Element(_)) {
                return Ok(true);
            }
        }
        Ok(false)
    }
}

#[cfg(test)]
#[path = "content_tests.rs"]
mod tests;
