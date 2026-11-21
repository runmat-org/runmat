//! Extract searchable text with the HTML5 tokenizer, including raw-text and
//! character-reference handling. No HTML is rendered or executed here.

use html5ever::tokenizer::{
    states::RawKind, BufferQueue, TagKind, Token, TokenSink, TokenSinkResult, Tokenizer,
    TokenizerOpts,
};
use std::cell::RefCell;
use std::io;

#[derive(Default)]
struct Text {
    title: String,
    body: String,
    reading_title: bool,
    body_started: bool,
    in_head: bool,
    ignored_raw: bool,
    template_depth: usize,
}

impl Text {
    fn begin_body(&mut self) {
        self.body_started = true;
        self.in_head = false;
    }
}

fn starts_body(name: &str, start: bool) -> bool {
    // In the HTML "in head" insertion mode, a start tag outside this
    // set ends an omitted head. Do not infer the transition from a list
    // of particular body elements: <main>, custom elements, and other
    // content start the body just as <p> does.
    if start {
        !matches!(
            name,
            "html"
                | "head"
                | "base"
                | "basefont"
                | "bgsound"
                | "link"
                | "meta"
                | "title"
                | "noscript"
                | "noframes"
                | "style"
                | "script"
                | "template"
        )
    } else {
        matches!(name, "body" | "html" | "br")
    }
}

fn is_html_space(character: char) -> bool {
    matches!(character, ' ' | '\t' | '\n' | '\r' | '\x0c')
}

#[derive(Default)]
struct Extract(RefCell<Text>);

impl TokenSink for Extract {
    type Handle = ();

    fn process_token(&self, token: Token, _: u64) -> TokenSinkResult<()> {
        use html5ever::tokenizer::TokenSinkResult::{Continue, RawData};
        let mut text = self.0.borrow_mut();
        match token {
            Token::TagToken(tag) => {
                let start = tag.kind == TagKind::StartTag;
                let name = tag.name.as_ref();
                if text.template_depth == 0 && !text.body_started && starts_body(name, start) {
                    text.begin_body();
                }
                match name {
                    "script" | "style" | "noscript" | "xmp" | "iframe" | "noembed" | "noframes" => {
                        text.ignored_raw = start;
                        if start {
                            return RawData(if name == "script" {
                                RawKind::ScriptData
                            } else {
                                RawKind::Rawtext
                            });
                        }
                    }
                    "template" => {
                        if start {
                            text.template_depth += 1;
                        } else {
                            text.template_depth = text.template_depth.saturating_sub(1);
                        }
                    }
                    "head" if text.template_depth == 0 && !text.body_started => {
                        text.in_head = start
                    }
                    "textarea" => {
                        if text.template_depth == 0 {
                            text.body.push(' ');
                        }
                        if start {
                            // Markup in a text control is literal text. In a
                            // template it must not be able to end the template.
                            return RawData(RawKind::Rcdata);
                        }
                    }
                    "title" => {
                        text.reading_title = start
                            && text.template_depth == 0
                            && !text.body_started
                            && text.title.is_empty();
                        text.ignored_raw = start && !text.reading_title;
                        if start {
                            return RawData(RawKind::Rcdata);
                        }
                    }
                    "br" | "hr" | "p" | "div" | "section" | "main" | "article" | "li" | "tr"
                    | "td" | "th" | "pre" | "h1" | "h2" | "h3" | "h4" | "h5" | "h6"
                        if text.template_depth == 0 && text.body_started =>
                    {
                        text.body.push(' ');
                    }
                    _ => {}
                }
            }
            Token::CharacterTokens(chars) if text.template_depth == 0 && !text.ignored_raw => {
                if text.reading_title {
                    text.title.push_str(&chars);
                } else {
                    if !text.body_started && chars.chars().any(|ch| !is_html_space(ch)) {
                        text.begin_body();
                    }
                    if !text.in_head {
                        text.body.push_str(&chars);
                    }
                }
            }
            _ => {}
        }
        Continue
    }
}

pub(super) fn document(
    bytes: &[u8],
    check: impl Fn() -> io::Result<()>,
) -> io::Result<Option<(String, String)>> {
    let source = std::str::from_utf8(bytes)
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "HTML must be UTF-8"))?;
    let queue = BufferQueue::default();
    let tokenizer = Tokenizer::new(Extract::default(), TokenizerOpts::default());
    let mut start = 0;
    while start < source.len() {
        check()?;
        let mut end = (start + 64 * 1024).min(source.len());
        while !source.is_char_boundary(end) {
            end -= 1;
        }
        queue.push_back((&source[start..end]).into());
        let _ = tokenizer.feed(&queue);
        start = end;
    }
    tokenizer.end();
    check()?;
    let text = tokenizer.sink.0.into_inner();
    let normalize = |text: &str| text.split_whitespace().collect::<Vec<_>>().join(" ");
    let title = normalize(&text.title);
    let body = normalize(&text.body);
    Ok((!title.is_empty() && !body.is_empty() && body != title).then_some((title, body)))
}
