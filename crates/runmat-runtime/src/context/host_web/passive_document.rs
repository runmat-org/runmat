//! Resource admission for passive HTML. Parse the original bytes before
//! enabling any origin; do not rewrite the document or infer a directory grant.
use super::WebDocumentResourcePath;
use cssparser::{Parser, ParserInput, Token as CssToken};
use html5ever::tokenizer::{
    states::RawKind, BufferQueue, Tag, TagKind, Token, TokenSink, TokenSinkResult, Tokenizer,
    TokenizerOpts,
};
use runmat_process_host::local_document::{
    decode_resource_url_segment, passive_asset_kind, PassiveAssetKind, MAX_PASSIVE_ASSETS,
};
use std::{cell::RefCell, collections::BTreeMap, io};

const MAX_URL_BYTES: usize = 3072;
const HTML_INPUT_CHUNK: usize = 64 * 1024;
const MAX_CSS_NESTING: usize = 64;
const MAX_INLINE_SHEET_BYTES: usize = 256 * 1024;

pub(super) type AssetSet = BTreeMap<WebDocumentResourcePath, PassiveAssetKind>;

fn unsupported(feature: &'static str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, feature)
}

fn add(
    assets: &mut AssetSet,
    source: &WebDocumentResourcePath,
    url: &str,
    kind: PassiveAssetKind,
) -> io::Result<()> {
    let forbidden = || unsupported("HTML resources must stay in the selected document directory");
    let url = url.trim_ascii();
    let raw_path = url.split(['?', '#']).next().ok_or_else(forbidden)?;
    if url.len() > MAX_URL_BYTES
        || url.contains('\\')
        || url.chars().any(char::is_control)
        || raw_path.is_empty()
        || raw_path.starts_with('/')
        || raw_path
            .split('/')
            .next()
            .is_some_and(|head| head.contains(':'))
    {
        return Err(forbidden());
    }
    let mut resolved = source
        .as_path()
        .parent()
        .and_then(|path| path.to_str())
        .unwrap_or_default()
        .split('/')
        .filter(|part| !part.is_empty())
        .map(str::to_owned)
        .collect::<Vec<_>>();
    for part in raw_path.split('/') {
        match part {
            "." => {}
            ".." => {
                resolved.pop().ok_or_else(forbidden)?;
            }
            part => resolved.push(
                decode_resource_url_segment(part)
                    .ok_or_else(forbidden)?
                    .into_owned(),
            ),
        }
    }
    let name = resolved.join("/");
    if passive_asset_kind(&name) != Some(kind) {
        return Err(unsupported("unsupported passive HTML resource type"));
    }
    let key = WebDocumentResourcePath::from_decoded(&name)?;
    if !assets.contains_key(&key) && assets.len() >= MAX_PASSIVE_ASSETS {
        return Err(unsupported("too many HTML document assets"));
    }
    assets.insert(key, kind);
    Ok(())
}

/// Merge references without treating repetition, including CSS cycles, as
/// extra authority. Keep the same count bound across all source files.
pub(super) fn merge(into: &mut AssetSet, from: AssetSet) -> io::Result<()> {
    for (key, kind) in from {
        if !into.contains_key(&key) && into.len() >= MAX_PASSIVE_ASSETS {
            return Err(unsupported("too many HTML document assets"));
        }
        into.insert(key, kind);
    }
    Ok(())
}

pub(super) fn stylesheet(
    bytes: &[u8],
    source: &WebDocumentResourcePath,
    check: &dyn Fn() -> io::Result<()>,
) -> io::Result<AssetSet> {
    stylesheet_with_imports(bytes, source, check, true)
}

fn stylesheet_with_imports(
    bytes: &[u8],
    source: &WebDocumentResourcePath,
    check: &dyn Fn() -> io::Result<()>,
    imports_allowed: bool,
) -> io::Result<AssetSet> {
    let text = utf8(bytes)?;
    let mut assets = AssetSet::new();
    let mut input = ParserInput::new(text.strip_prefix('\u{feff}').unwrap_or(text));
    scan_css(
        &mut Parser::new(&mut input),
        source,
        &mut assets,
        check,
        0,
        imports_allowed,
    )
    .map_err(|error| match error.kind {
        cssparser::ParseErrorKind::Custom(error) => error,
        cssparser::ParseErrorKind::Basic(_) => unsupported("invalid passive stylesheet"),
    })?;
    Ok(assets)
}

fn scan_css<'i>(
    parser: &mut Parser<'i, '_>,
    source: &WebDocumentResourcePath,
    assets: &mut AssetSet,
    check: &dyn Fn() -> io::Result<()>,
    depth: usize,
    mut imports_open: bool,
) -> Result<(), cssparser::ParseError<'i, io::Error>> {
    if depth >= MAX_CSS_NESTING {
        return Err(parser.new_custom_error(unsupported("passive stylesheet is nested too deeply")));
    }
    let mut tokens = 0usize;
    while !parser.is_exhausted() {
        if tokens.is_multiple_of(256) {
            check().map_err(|error| parser.new_custom_error(error))?;
        }
        tokens += 1;
        let token = parser.next()?.clone();
        match token {
            CssToken::AtKeyword(name) if name.eq_ignore_ascii_case("import") => {
                if !imports_open {
                    return Err(parser
                        .new_custom_error(unsupported("CSS imports must precede style rules")));
                }
                let url = parser.expect_url_or_string()?;
                // The passive graph currently admits unconditional imports.
                // We cannot interpret another grammar as a URL list.
                parser.expect_semicolon()?;
                add(assets, source, &url, PassiveAssetKind::Stylesheet)
                    .map_err(|error| parser.new_custom_error(error))?;
            }
            CssToken::AtKeyword(name) if name.eq_ignore_ascii_case("charset") => {
                if tokens != 1 || !imports_open {
                    return Err(parser
                        .new_custom_error(unsupported("CSS encoding must precede style rules")));
                }
                let charset = parser.expect_string()?.clone();
                if !charset.eq_ignore_ascii_case("utf-8") {
                    return Err(
                        parser.new_custom_error(unsupported("passive stylesheets must use UTF-8"))
                    );
                }
                parser.expect_semicolon()?;
            }
            CssToken::AtKeyword(name) if name.eq_ignore_ascii_case("font-face") => {
                return Err(parser.new_custom_error(unsupported(
                    "font sources are unavailable in passive HTML",
                )));
            }
            CssToken::UnquotedUrl(url) => {
                imports_open = false;
                add(assets, source, &url, PassiveAssetKind::RasterImage)
                    .map_err(|error| parser.new_custom_error(error))?;
            }
            CssToken::Function(name) if name.eq_ignore_ascii_case("url") => {
                imports_open = false;
                let url = parser.parse_nested_block::<_, _, io::Error>(|body| {
                    Ok(body.expect_string()?.clone())
                })?;
                add(assets, source, &url, PassiveAssetKind::RasterImage)
                    .map_err(|error| parser.new_custom_error(error))?;
            }
            CssToken::Function(name)
                if ["src", "image-set", "-webkit-image-set", "image", "attr"]
                    .iter()
                    .any(|feature| name.eq_ignore_ascii_case(feature)) =>
            {
                return Err(parser.new_custom_error(unsupported(
                    "computed or alternative CSS resource sources are unavailable in passive HTML",
                )));
            }
            CssToken::Function(_)
            | CssToken::ParenthesisBlock
            | CssToken::SquareBracketBlock
            | CssToken::CurlyBracketBlock => {
                imports_open = false;
                parser.parse_nested_block(|body| {
                    scan_css(body, source, assets, check, depth + 1, false)
                })?;
            }
            token if token.is_parse_error() => {
                return Err(parser.new_custom_error(unsupported("invalid passive stylesheet")));
            }
            _ => imports_open = false,
        }
    }
    Ok(())
}

struct HtmlState {
    assets: AssetSet,
    inline_sheet: Option<String>,
    error: Option<io::Error>,
}

struct HtmlSink<'a> {
    source: &'a WebDocumentResourcePath,
    check: &'a dyn Fn() -> io::Result<()>,
    state: RefCell<HtmlState>,
}

impl HtmlSink<'_> {
    fn scan_sheet(
        &self,
        state: &mut HtmlState,
        sheet: &str,
        imports_allowed: bool,
    ) -> io::Result<()> {
        merge(
            &mut state.assets,
            stylesheet_with_imports(sheet.as_bytes(), self.source, self.check, imports_allowed)?,
        )
    }

    fn start_tag(&self, state: &mut HtmlState, tag: &Tag) -> io::Result<Option<RawKind>> {
        let name = tag.name.as_ref();
        let attr = |name: &str| {
            tag.attrs
                .iter()
                .find(|attr| attr.name.local.as_ref() == name)
                .map(|attr| attr.value.as_ref())
        };
        if matches!(
            name,
            "script"
                | "base"
                | "iframe"
                | "frame"
                | "frameset"
                | "fencedframe"
                | "portal"
                | "object"
                | "embed"
                | "applet"
                | "template"
                | "noscript"
                | "noembed"
                | "noframes"
                | "form"
                | "input"
                | "button"
                | "textarea"
                | "select"
                | "audio"
                | "video"
                | "source"
                | "track"
                | "picture"
                | "svg"
                | "math"
                | "plaintext"
                | "xmp"
        ) || tag.attrs.iter().any(|attr| {
            attr.name.local.as_ref().starts_with("on")
                || matches!(
                    attr.name.local.as_ref(),
                    "srcdoc"
                        | "srcset"
                        | "imagesrcset"
                        | "action"
                        | "formaction"
                        | "ping"
                        | "integrity"
                        | "crossorigin"
                        | "manifest"
                        | "codebase"
                        | "archive"
                        | "poster"
                        | "dynsrc"
                        | "lowsrc"
                        | "longdesc"
                        | "profile"
                        | "xlink:href"
                )
        }) {
            return Err(unsupported(
                "document uses active or unsupported content outside the passive HTML policy",
            ));
        }
        if name == "meta"
            && (attr("http-equiv").is_some_and(|directive| {
                !directive.eq_ignore_ascii_case("content-type")
                    || !attr("content").is_some_and(plain_utf8_content_type)
            }) || attr("charset")
                .is_some_and(|charset| !charset.trim_ascii().eq_ignore_ascii_case("utf-8")))
        {
            return Err(unsupported(
                "passive HTML requires UTF-8 and no HTTP-equivalent metadata",
            ));
        }
        if let Some(style) = attr("style") {
            if style.len() > MAX_INLINE_SHEET_BYTES {
                return Err(unsupported("inline stylesheet exceeds its byte limit"));
            }
            self.scan_sheet(state, style, false)?;
        }
        if let Some(image) = attr("background") {
            add(
                &mut state.assets,
                self.source,
                image,
                PassiveAssetKind::RasterImage,
            )?;
        }
        if let Some(src) = attr("src") {
            if name != "img" {
                return Err(unsupported(
                    "only raster images can use the passive HTML src attribute",
                ));
            }
            add(
                &mut state.assets,
                self.source,
                src,
                PassiveAssetKind::RasterImage,
            )?;
        }
        if name == "link" {
            let mut rel = attr("rel").unwrap_or_default().split_ascii_whitespace();
            let first = rel.next().unwrap_or_default();
            let second = rel.next();
            let kind = if first.eq_ignore_ascii_case("stylesheet") && second.is_none() {
                PassiveAssetKind::Stylesheet
            } else if (first.eq_ignore_ascii_case("icon") && second.is_none())
                || (first.eq_ignore_ascii_case("shortcut")
                    && second.is_some_and(|second| second.eq_ignore_ascii_case("icon"))
                    && rel.next().is_none())
            {
                PassiveAssetKind::RasterImage
            } else {
                return Err(unsupported("unsupported linked passive HTML resource"));
            };
            let href =
                attr("href").ok_or_else(|| unsupported("linked HTML resource has no address"))?;
            add(&mut state.assets, self.source, href, kind)?;
        } else if let Some(href) = attr("href") {
            if !matches!(name, "a" | "area")
                || !href.trim_ascii().starts_with('#')
                || attr("target").is_some_and(|target| !target.eq_ignore_ascii_case("_self"))
                || attr("download").is_some()
            {
                return Err(unsupported(
                    "passive HTML links must stay in the original document",
                ));
            }
        }
        if name == "style" {
            if attr("type").is_some_and(|kind| !kind.eq_ignore_ascii_case("text/css")) {
                return Err(unsupported("passive HTML supports only CSS style blocks"));
            }
            state.inline_sheet = Some(String::new());
            return Ok(Some(RawKind::Rawtext));
        }
        Ok((name == "title").then_some(RawKind::Rcdata))
    }
}

impl TokenSink for HtmlSink<'_> {
    type Handle = ();

    fn process_token(&self, token: Token, _: u64) -> TokenSinkResult<()> {
        let mut state = self.state.borrow_mut();
        if state.error.is_some() {
            return TokenSinkResult::Continue;
        }
        let result = match token {
            Token::TagToken(tag) if tag.kind == TagKind::StartTag => {
                self.start_tag(&mut state, &tag)
            }
            Token::TagToken(tag) if tag.name.as_ref() == "style" => {
                match state.inline_sheet.take() {
                    Some(sheet) => self.scan_sheet(&mut state, &sheet, true).map(|()| None),
                    None => Err(unsupported("unmatched HTML style block")),
                }
            }
            Token::CharacterTokens(text) => {
                if let Some(sheet) = &mut state.inline_sheet {
                    if text.len() > MAX_INLINE_SHEET_BYTES.saturating_sub(sheet.len()) {
                        state.error = Some(unsupported("inline stylesheet exceeds its byte limit"));
                        return TokenSinkResult::Continue;
                    }
                    sheet.push_str(&text);
                }
                Ok(None)
            }
            Token::ParseError(_) | Token::NullCharacterToken => {
                Err(unsupported("invalid passive HTML"))
            }
            _ => Ok(None),
        };
        match result {
            Ok(Some(raw)) => TokenSinkResult::RawData(raw),
            Ok(None) => TokenSinkResult::Continue,
            Err(error) => {
                state.error = Some(error);
                TokenSinkResult::Continue
            }
        }
    }
}

pub(super) fn html(
    bytes: &[u8],
    source: &WebDocumentResourcePath,
    check: &dyn Fn() -> io::Result<()>,
) -> io::Result<AssetSet> {
    let text = utf8(bytes)?;
    let queue = BufferQueue::default();
    let tokenizer = Tokenizer::new(
        HtmlSink {
            source,
            check,
            state: RefCell::new(HtmlState {
                assets: AssetSet::new(),
                inline_sheet: None,
                error: None,
            }),
        },
        TokenizerOpts::default(),
    );
    let mut start = 0;
    while start < text.len() {
        check()?;
        let mut end = (start + HTML_INPUT_CHUNK).min(text.len());
        while !text.is_char_boundary(end) {
            end -= 1;
        }
        queue.push_back((&text[start..end]).into());
        let _ = tokenizer.feed(&queue);
        if let Some(error) = tokenizer.sink.state.borrow_mut().error.take() {
            return Err(error);
        }
        start = end;
    }
    tokenizer.end();
    check()?;
    let state = tokenizer.sink.state.into_inner();
    if let Some(error) = state.error {
        return Err(error);
    }
    if state.inline_sheet.is_some() {
        return Err(unsupported("unclosed HTML style block"));
    }
    Ok(state.assets)
}

fn utf8(bytes: &[u8]) -> io::Result<&str> {
    std::str::from_utf8(bytes)
        .map_err(|_| unsupported("passive HTML and stylesheets must use UTF-8"))
}

fn plain_utf8_content_type(value: &str) -> bool {
    let Some((mime, charset)) = value.split_once(';') else {
        return false;
    };
    mime.trim_ascii().eq_ignore_ascii_case("text/html")
        && charset.trim_ascii().eq_ignore_ascii_case("charset=utf-8")
}
