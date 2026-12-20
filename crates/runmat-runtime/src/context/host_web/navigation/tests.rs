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
