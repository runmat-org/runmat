//! Present signatures from an already loaded library in the selected viewer.

use super::invoke_native;
use crate::call::BuiltinArguments;
use crate::context::{
    host_allocation::{
        host_allocation_runtime_error, require_unbounded_workspace, CapturedHostAllocation,
    },
    GeneratedWebViewerReport, RuntimeContext, WebViewerContent, WebViewerOptions, WebViewerRequest,
    MAX_VIEWER_DOCUMENT_BYTES,
};
use crate::execution::RootedValueSequence;
use crate::{build_runtime_error, BuiltinResult, GpuGatherRetry, RuntimeError};
use runmat_builtins::NativeFfiOperation;
use runmat_value::{Utf8Text, Value};

const NAME: &str = "libfunctionsview";

pub(super) fn character_alias(value: &Value, runtime: &RuntimeContext) -> BuiltinResult<Utf8Text> {
    let invalid = || error("InvalidAlias", "expected a nonempty character vector");
    let Value::CharArray(chars) = value else {
        return Err(invalid());
    };
    if crate::builtins::common::shape::effective_rank(&chars.shape) > 2
        || (chars.rows != 1 && chars.cols != 1)
        || chars.data().is_empty()
        || chars.data().len() > MAX_VIEWER_DOCUMENT_BYTES
    {
        return Err(invalid());
    }
    chars.validate_layout().map_err(|_| invalid())?;
    crate::call::argument_text::copy_chars(chars.data(), Some(runtime))
}

impl RuntimeContext {
    /// Open a new application viewer for an already loaded native library.
    /// The embedding host must install a prepared viewer and acknowledge the
    /// new tab. The alias must already belong to the selected native registry.
    /// This entry never substitutes an external browser for the viewer.
    pub async fn show_loaded_library_functions(&self, alias: &str) -> BuiltinResult<()> {
        if alias.len() > MAX_VIEWER_DOCUMENT_BYTES
            || alias.trim().is_empty()
            || alias.chars().any(char::is_control)
        {
            return Err(error("InvalidAlias", "expected a loaded library alias"));
        }
        let presenter = self
            .selected_web_viewer()
            .ok_or_else(|| error("ViewerUnavailable", "no application viewer is selected"))?;
        let allocation_error = |failure| {
            host_allocation_runtime_error(
                Some(self),
                "RunMat:libfunctionsview:HostAllocation",
                "could not use the selected library viewer allocation",
                failure,
            )
        };
        let authority = CapturedHostAllocation::capture(self).map_err(allocation_error)?;
        require_unbounded_workspace(
            Some(self),
            NAME,
            "native library viewer transport requires an unbounded workspace",
        )?;
        let arguments = BuiltinArguments::from_borrowed(&[Value::string(alias)], Some(self))?;
        let rows = invoke_native(
            Some(self.clone()),
            NativeFfiOperation::FunctionViewRows,
            arguments,
            1,
        )
        .await?;
        let check = || authority.check(self).map_err(allocation_error);
        check()?;
        let request = WebViewerRequest {
            content: WebViewerContent::GeneratedReport(
                GeneratedWebViewerReport::native_library_signatures(
                    alias,
                    render_document(alias, rows.value())?,
                ),
            ),
            options: WebViewerOptions {
                new_tab: true,
                hide_address_box: true,
                hide_toolbar: true,
            },
        };
        self.present_to_selected_web_viewer(&presenter, request, false, |_, _| {
            check()?;
            Ok(RootedValueSequence::empty())
        })
        .await?;
        Ok(())
    }
}

fn error(kind: &str, explanation: &str) -> RuntimeError {
    build_runtime_error(format!("{NAME}: {explanation}"))
        .with_builtin(NAME)
        .with_identifier(format!("RunMat:{NAME}:{kind}"))
        .with_gpu_gather_retry(GpuGatherRetry::Never)
        .build()
}

fn invalid_rows() -> RuntimeError {
    error(
        "InvalidSignatureRows",
        "the native adapter returned invalid signature rows",
    )
}

fn render_document(alias: &str, rows: &Value) -> BuiltinResult<String> {
    let Value::Cell(rows) = rows else {
        return Err(invalid_rows());
    };
    rows.validate_layout().map_err(|_| invalid_rows())?;
    if rows.shape.len() != 2 || rows.cols != 3 {
        return Err(invalid_rows());
    }
    let mut html = String::new();
    append(
        &mut html,
        "<!doctype html><meta charset=\"utf-8\"><meta http-equiv=\"Content-Security-Policy\" content=\"default-src 'none'\"><title>",
    )?;
    append_text(&mut html, alias)?;
    append(&mut html, "</title><h1>")?;
    append_text(&mut html, alias)?;
    append(
        &mut html,
        "</h1><table><thead><tr><th>Return Type</th><th>Name</th><th>Arguments</th></tr></thead><tbody>",
    )?;
    for row in rows.data().chunks_exact(3) {
        append(&mut html, "<tr>")?;
        for value in row {
            let Value::String(text) = value else {
                return Err(invalid_rows());
            };
            append(&mut html, "<td>")?;
            append_text(&mut html, text.as_str().ok_or_else(invalid_rows)?)?;
            append(&mut html, "</td>")?;
        }
        append(&mut html, "</tr>")?;
    }
    append(&mut html, "</tbody></table>")?;
    Ok(html)
}

fn append_text(html: &mut String, text: &str) -> BuiltinResult<()> {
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
        start = offset + 1; // All escaped characters are ASCII.
    }
    append(html, &text[start..])
}

fn append(html: &mut String, text: &str) -> BuiltinResult<()> {
    if text.len() > MAX_VIEWER_DOCUMENT_BYTES - html.len() {
        return Err(error(
            "DocumentTooLarge",
            "native function signatures exceed the viewer byte limit",
        ));
    }
    html.push_str(text);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use runmat_value::CellArray;

    #[test]
    fn library_signature_document_escapes_metadata_as_text() {
        let rows = Value::Cell(
            CellArray::new(
                vec![
                    Value::string("int32"),
                    Value::string("</td><script>"),
                    Value::string("α &'\""),
                ],
                1,
                3,
            )
            .unwrap(),
        );
        let html = render_document("<fixture>", &rows).unwrap();
        assert!(html.contains("<title>&lt;fixture&gt;</title>"));
        assert!(html.contains("<td>&lt;/td&gt;&lt;script&gt;</td>"));
        assert!(html.contains("<td>α &amp;&#39;&quot;</td>"));
        assert!(!html.contains("<script>"));
    }
}
