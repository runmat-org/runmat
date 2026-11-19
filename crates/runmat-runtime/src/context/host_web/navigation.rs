//! Interpret web inputs before selecting a browser or viewer capability.
use super::ExternalWebTarget;
use crate::RuntimeError;
use url::Url;

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct WebViewerOptions {
    pub new_tab: bool,
    /// Applied when the host creates a viewer tab.
    pub hide_address_box: bool,
    /// Applied when the host creates a viewer tab.
    pub hide_toolbar: bool,
}

/// A location that still needs resolution under the selected filesystem.
/// Neither variant is authority to open an OS path.
#[derive(Debug, Eq, PartialEq)]
pub enum WebFileLocation<'a> {
    Path(&'a str),
    AbsoluteFileUrl(Url),
}

pub enum WebNavigation<'a> {
    /// Reuse the most recent viewer, or create an empty tab if none exists.
    BlankViewer,
    External(ExternalWebTarget),
    /// Resolve and authorize the file before handing it to a system browser.
    ExternalFile(WebFileLocation<'a>),
    ViewerFile(WebFileLocation<'a>, WebViewerOptions),
    InlineHtml(&'a str, WebViewerOptions),
}

impl<'a> WebNavigation<'a> {
    /// Extract the destination and presentation flags after scalar text
    /// conversion. The owning viewer or browser performs these effects.
    pub fn parse(
        address: Option<&'a str>,
        options: impl IntoIterator<Item = &'a str>,
    ) -> Result<Self, RuntimeError> {
        let mut options = options.into_iter();
        let Some(address) = address else {
            return if options.next().is_none() {
                Ok(Self::BlankViewer)
            } else {
                Err(invalid("browser options require an address"))
            };
        };
        if address.is_empty() || address.contains('\0') {
            return Err(invalid("the address must be nonempty and contain no NUL"));
        }

        let mut use_browser = false;
        let mut viewer = WebViewerOptions::default();
        for option in options {
            match option {
                "-browser" => use_browser = true,
                "-new" => viewer.new_tab = true,
                "-noaddressbox" => viewer.hide_address_box = true,
                "-notoolbar" => {
                    viewer.hide_address_box = true;
                    viewer.hide_toolbar = true;
                }
                _ => return Err(invalid("unknown browser option")),
            }
        }

        let location = match uri_prefix(address) {
            Some((protocol, tail)) if protocol.eq_ignore_ascii_case("text") => {
                if use_browser {
                    return Err(invalid("inline HTML requires the HTML Viewer"));
                }
                let html = tail
                    .strip_prefix("//")
                    .ok_or_else(|| invalid("inline HTML requires the text:// scheme"))?;
                return Ok(Self::InlineHtml(html, viewer));
            }
            Some((protocol, tail)) if protocol.eq_ignore_ascii_case("file") => {
                if !tail.starts_with("///")
                    || tail.starts_with("////")
                    || tail.contains('\\')
                    || address.chars().any(char::is_control)
                {
                    return Err(invalid("file URLs require a local absolute path"));
                }
                let url = Url::parse(address)
                    .ok()
                    .filter(|url| !url.has_host())
                    .ok_or_else(|| invalid("invalid local file URL"))?;
                WebFileLocation::AbsoluteFileUrl(url)
            }
            Some(_) => return ExternalWebTarget::parse(address).map(Self::External),
            None => WebFileLocation::Path(address),
        };
        if use_browser {
            Ok(Self::ExternalFile(location))
        } else {
            Ok(Self::ViewerFile(location, viewer))
        }
    }
}

fn uri_prefix(address: &str) -> Option<(&str, &str)> {
    let (prefix, tail) = address.split_once(':')?;
    let mut bytes = prefix.bytes();
    if !bytes.next()?.is_ascii_alphabetic()
        || prefix.len() == 1
        || bytes.any(|byte| !byte.is_ascii_alphanumeric() && !b"+-.".contains(&byte))
    {
        // Keep a Windows drive prefix intact on every Runtime product; the
        // selected filesystem decides whether that path is addressable.
        return None;
    }
    Some((prefix, tail))
}

fn invalid(detail: &'static str) -> RuntimeError {
    crate::build_runtime_error(format!("web: {detail}"))
        .with_builtin("web")
        .with_identifier("RunMat:web:InvalidArgument")
        .with_gpu_gather_retry(crate::GpuGatherRetry::Never)
        .build()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn web_controls_keep_external_and_viewer_destinations_separate() {
        assert!(matches!(
            WebNavigation::parse(None, []),
            Ok(WebNavigation::BlankViewer)
        ));
        assert!(matches!(
            WebNavigation::parse(Some("https://example.test/"), ["-new", "-notoolbar"]),
            Ok(WebNavigation::External(_))
        ));
        for options in [["-notoolbar", "-new"], ["-new", "-notoolbar"]] {
            assert!(matches!(
                WebNavigation::parse(Some("docs/a b.html"), options),
                Ok(WebNavigation::ViewerFile(
                    WebFileLocation::Path("docs/a b.html"),
                    WebViewerOptions {
                        new_tab: true,
                        hide_address_box: true,
                        hide_toolbar: true
                    }
                ))
            ));
        }
        assert!(matches!(
            WebNavigation::parse(Some("C:\\work\\report.html"), ["-browser"]),
            Ok(WebNavigation::ExternalFile(WebFileLocation::Path(
                "C:\\work\\report.html"
            )))
        ));
        assert!(matches!(
            WebNavigation::parse(Some("file:///workspace/a%20b.html#summary"), ["-browser"]),
            Ok(WebNavigation::ExternalFile(WebFileLocation::AbsoluteFileUrl(url)))
                if url.path() == "/workspace/a%20b.html" && url.fragment() == Some("summary")
        ));
        assert!(matches!(
            WebNavigation::parse(Some("text://<h1>a</h1>\n<p>b</p>"), ["-noaddressbox"]),
            Ok(WebNavigation::InlineHtml(
                "<h1>a</h1>\n<p>b</p>",
                WebViewerOptions {
                    new_tab: false,
                    hide_address_box: true,
                    hide_toolbar: false
                }
            ))
        ));
        assert!(WebNavigation::parse(Some("text://<h1>a</h1>"), ["-browser"]).is_err());
        assert!(WebNavigation::parse(Some("file://host/workspace/a.html"), []).is_err());
        assert!(WebNavigation::parse(Some("file:////host/workspace/a.html"), []).is_err());
        assert!(WebNavigation::parse(Some("unknown:external"), []).is_err());
        assert!(WebNavigation::parse(Some("a.html"), ["-unknown"]).is_err());
    }
}
