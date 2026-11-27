//! Interpreter 'html' (uilabel): the inline HTML a label displays.
//!
//! Tags: `b`/`strong`, `i`/`em`, `u`, `sup`, `sub`, `a href`, `font`
//! (`color`, `face`, `size`), `span style` (`color`, `font-weight`,
//! `font-style`, `font-size`, `font-family`, `text-decoration`), `br`,
//! the block tags `p`, `div` and `h1`-`h6` (headings bold), and lists
//! (`ul`/`ol` with `li`). Character references (`&lt;`, `&amp;`, `&#38;`,
//! `&#x26;` and the common named ones) are decoded and runs of white space
//! collapse to one space. Other tags are dropped; their text is kept.

use super::{MarkupAngle, MarkupStyle, MarkupText, MarkupWeight, MAX_SCRIPT_LEVEL};

/// Deepest element nesting tracked; deeper tags still close in order.
const MAX_DEPTH: usize = 64;

enum List {
    Bullets,
    Numbers(u32),
}

struct Element {
    name: String,
    style: MarkupStyle,
}

pub(super) fn parse(text: &str) -> MarkupText {
    let mut out = MarkupText::default();
    let mut stack: Vec<Element> = Vec::new();
    let mut lists: Vec<List> = Vec::new();
    let mut style = MarkupStyle::default();
    // A space waits until the next printed character, so leading and
    // repeated white space disappears.
    let mut pending_space: Option<MarkupStyle> = None;
    let mut at_line_start = true;
    let mut rest = text;
    let newline = |out: &mut MarkupText, style: &MarkupStyle, at_line_start: &mut bool| {
        out.push("\n", style);
        *at_line_start = true;
    };
    while !rest.is_empty() {
        if let Some(after) = rest.strip_prefix("<!--") {
            rest = after.find("-->").map_or("", |end| &after[end + 3..]);
            continue;
        }
        if rest.starts_with('<') {
            if let Some(end) = rest.find('>') {
                let tag = &rest[1..end];
                rest = &rest[end + 1..];
                let closing = tag.starts_with('/');
                let body = tag.trim_start_matches('/').trim_end_matches('/').trim();
                let name_end = body
                    .find(|ch: char| ch.is_whitespace())
                    .unwrap_or(body.len());
                let name = body[..name_end].to_ascii_lowercase();
                let attributes = &body[name_end..];
                let block = matches!(
                    name.as_str(),
                    "p" | "div" | "h1" | "h2" | "h3" | "h4" | "h5" | "h6" | "ul" | "ol" | "li"
                );
                if name == "br" {
                    newline(&mut out, &style, &mut at_line_start);
                    pending_space = None;
                    continue;
                }
                if block && !at_line_start {
                    newline(&mut out, &style, &mut at_line_start);
                    pending_space = None;
                }
                if closing {
                    if let Some(index) = stack.iter().rposition(|element| element.name == name) {
                        style = stack[index].style.clone();
                        stack.truncate(index);
                    }
                    if matches!(name.as_str(), "ul" | "ol") {
                        lists.pop();
                    }
                    continue;
                }
                if tag.ends_with('/') || stack.len() >= MAX_DEPTH {
                    continue;
                }
                stack.push(Element {
                    name: name.clone(),
                    style: style.clone(),
                });
                match name.as_str() {
                    "b" | "strong" | "h1" | "h2" | "h3" | "h4" | "h5" | "h6" => {
                        style.weight = MarkupWeight::Bold
                    }
                    "i" | "em" | "cite" | "var" => style.angle = MarkupAngle::Italic,
                    "u" | "ins" => style.underline = true,
                    "sup" => style.script = (style.script + 1).min(MAX_SCRIPT_LEVEL),
                    "sub" => style.script = (style.script - 1).max(-MAX_SCRIPT_LEVEL),
                    "a" => {
                        style.link =
                            Some(attribute(attributes, "href").unwrap_or_default().to_owned())
                    }
                    "font" => {
                        if let Some(color) = attribute(attributes, "color").and_then(css_color) {
                            style.color = Some(color);
                        }
                        if let Some(face) = attribute(attributes, "face") {
                            font_family(&mut style, face);
                        }
                        if let Some(size) = attribute(attributes, "size").and_then(font_tag_size) {
                            style.font_size = Some(size);
                        }
                    }
                    "ul" => lists.push(List::Bullets),
                    "ol" => lists.push(List::Numbers(0)),
                    "li" => {
                        let marker = match lists.last_mut() {
                            Some(List::Numbers(count)) => {
                                *count += 1;
                                format!("{count}. ")
                            }
                            _ => "• ".to_owned(),
                        };
                        let indent = "  ".repeat(lists.len().saturating_sub(1));
                        out.push(&format!("{indent}{marker}"), &style);
                        at_line_start = false;
                    }
                    _ => {}
                }
                if let Some(css) = attribute(attributes, "style") {
                    apply_css(&mut style, css);
                }
                continue;
            }
        }
        // Text up to the next tag.
        let first = rest.chars().next().map_or(1, char::len_utf8);
        let end = rest[first..]
            .find('<')
            .map_or(rest.len(), |index| index + first);
        let (chunk, after) = rest.split_at(end);
        rest = after;
        let decoded = decode_entities(chunk);
        for ch in decoded.chars() {
            if ch.is_whitespace() && ch != '\u{a0}' {
                // The space keeps the style of the text it follows.
                if !at_line_start && pending_space.is_none() {
                    pending_space = Some(style.clone());
                }
                continue;
            }
            if let Some(space) = pending_space.take() {
                out.push(" ", &space);
            }
            let mut buffer = [0u8; 4];
            out.push(ch.encode_utf8(&mut buffer), &style);
            at_line_start = false;
        }
    }
    if out.runs.is_empty() {
        out.runs.push(super::MarkupRun {
            text: String::new(),
            style: MarkupStyle::default(),
        });
    }
    out
}

/// The value of attribute `name` in a tag body, quoted or bare.
fn attribute<'a>(attributes: &'a str, name: &str) -> Option<&'a str> {
    let lower = attributes.to_ascii_lowercase();
    let mut search = 0;
    while let Some(found) = lower[search..].find(name) {
        let start = search + found;
        search = start + name.len();
        let preceded = start == 0 || lower.as_bytes()[start - 1].is_ascii_whitespace();
        let after = attributes[search..].trim_start();
        if !preceded || !after.starts_with('=') {
            continue;
        }
        let value = after[1..].trim_start();
        return Some(match value.chars().next() {
            Some(quote @ ('"' | '\'')) => {
                let inner = &value[1..];
                &inner[..inner.find(quote).unwrap_or(inner.len())]
            }
            _ => {
                &value[..value
                    .find(|ch: char| ch.is_whitespace())
                    .unwrap_or(value.len())]
            }
        });
    }
    None
}

fn font_family(style: &mut MarkupStyle, family: &str) {
    let first = family
        .split(',')
        .next()
        .unwrap_or("")
        .trim()
        .trim_matches(['"', '\'']);
    if !first.is_empty() {
        style.font_name = Some(first.to_owned());
    }
}

/// `<font size>`: 1-7 (or +n/-n from 3) as the HTML 3.2 sizes in points.
fn font_tag_size(size: &str) -> Option<f32> {
    let size = size.trim();
    let level = match size.chars().next()? {
        '+' => 3 + size[1..].parse::<i32>().ok()?,
        '-' => 3 - size[1..].parse::<i32>().ok()?,
        _ => size.parse::<i32>().ok()?,
    };
    Some([7.5, 10.0, 12.0, 13.5, 18.0, 24.0, 36.0][level.clamp(1, 7) as usize - 1])
}

/// A CSS length in points (`px`, `pt`, `em`; bare numbers are pixels).
fn css_size(value: &str) -> Option<f32> {
    let value = value.trim();
    let (number, scale) = if let Some(number) = value.strip_suffix("px") {
        (number, 0.75)
    } else if let Some(number) = value.strip_suffix("pt") {
        (number, 1.0)
    } else if let Some(number) = value.strip_suffix("em") {
        (number, 12.0)
    } else {
        (value, 0.75)
    };
    let size = number.trim().parse::<f32>().ok()? * scale;
    (size.is_finite() && size > 0.0).then_some(size.min(512.0))
}

fn apply_css(style: &mut MarkupStyle, css: &str) {
    for declaration in css.split(';') {
        let Some((property, value)) = declaration.split_once(':') else {
            continue;
        };
        let value = value.trim();
        match property.trim().to_ascii_lowercase().as_str() {
            "color" => {
                if let Some(color) = css_color(value) {
                    style.color = Some(color);
                }
            }
            "font-weight" => {
                style.weight = match value.to_ascii_lowercase().as_str() {
                    "bold" | "bolder" | "600" | "700" | "800" | "900" => MarkupWeight::Bold,
                    _ => MarkupWeight::Normal,
                }
            }
            "font-style" => {
                style.angle = match value.to_ascii_lowercase().as_str() {
                    "italic" | "oblique" => MarkupAngle::Italic,
                    _ => MarkupAngle::Normal,
                }
            }
            "font-size" => {
                if let Some(size) = css_size(value) {
                    style.font_size = Some(size);
                }
            }
            "font-family" => font_family(style, value),
            "text-decoration" => style.underline = value.to_ascii_lowercase().contains("underline"),
            _ => {}
        }
    }
}

/// A CSS color: a name, `#rgb`, `#rrggbb` or `rgb(r, g, b)`.
pub(super) fn css_color(value: &str) -> Option<[f32; 3]> {
    let value = value.trim().to_ascii_lowercase();
    if let Some(hex) = value.strip_prefix('#') {
        let digits: Vec<u32> = hex
            .chars()
            .map(|ch| ch.to_digit(16))
            .collect::<Option<_>>()?;
        return match digits.as_slice() {
            [r, g, b] => Some([*r, *g, *b].map(|c| (c * 17) as f32 / 255.0)),
            [r1, r2, g1, g2, b1, b2] => {
                Some([r1 * 16 + r2, g1 * 16 + g2, b1 * 16 + b2].map(|c| c as f32 / 255.0))
            }
            _ => None,
        };
    }
    if let Some(inner) = value
        .strip_prefix("rgb(")
        .and_then(|inner| inner.strip_suffix(')'))
    {
        let parts: Vec<f32> = inner
            .split(',')
            .map(|part| part.trim().parse::<f32>().ok())
            .collect::<Option<_>>()?;
        return (parts.len() == 3 && parts.iter().all(|c| (0.0..=255.0).contains(c)))
            .then(|| [parts[0] / 255.0, parts[1] / 255.0, parts[2] / 255.0]);
    }
    let byte = |r: u8, g: u8, b: u8| Some([r, g, b].map(|c| f32::from(c) / 255.0));
    match value.as_str() {
        "black" => byte(0, 0, 0),
        "white" => byte(255, 255, 255),
        "red" => byte(255, 0, 0),
        "green" => byte(0, 128, 0),
        "lime" => byte(0, 255, 0),
        "blue" => byte(0, 0, 255),
        "navy" => byte(0, 0, 128),
        "yellow" => byte(255, 255, 0),
        "cyan" | "aqua" => byte(0, 255, 255),
        "magenta" | "fuchsia" => byte(255, 0, 255),
        "gray" | "grey" => byte(128, 128, 128),
        "silver" => byte(192, 192, 192),
        "maroon" => byte(128, 0, 0),
        "olive" => byte(128, 128, 0),
        "purple" => byte(128, 0, 128),
        "teal" => byte(0, 128, 128),
        "orange" => byte(255, 165, 0),
        "brown" => byte(165, 42, 42),
        "pink" => byte(255, 192, 203),
        "darkgreen" => byte(0, 100, 0),
        "darkred" => byte(139, 0, 0),
        "darkblue" => byte(0, 0, 139),
        _ => None,
    }
}

/// Decode character references.
fn decode_entities(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(start) = rest.find('&') {
        out.push_str(&rest[..start]);
        rest = &rest[start..];
        let decoded = rest[1..]
            .find(';')
            .filter(|end| *end <= 10)
            .and_then(|end| {
                let name = &rest[1..end + 1];
                let ch = if let Some(number) = name.strip_prefix("#x").or(name.strip_prefix("#X")) {
                    u32::from_str_radix(number, 16)
                        .ok()
                        .and_then(char::from_u32)
                } else if let Some(number) = name.strip_prefix('#') {
                    number.parse::<u32>().ok().and_then(char::from_u32)
                } else {
                    match name {
                        "lt" => Some('<'),
                        "gt" => Some('>'),
                        "amp" => Some('&'),
                        "quot" => Some('"'),
                        "apos" => Some('\''),
                        "nbsp" => Some('\u{a0}'),
                        "copy" => Some('©'),
                        "reg" => Some('®'),
                        "deg" => Some('°'),
                        "plusmn" => Some('±'),
                        "micro" => Some('µ'),
                        "times" => Some('×'),
                        "divide" => Some('÷'),
                        "middot" => Some('·'),
                        "bull" => Some('•'),
                        "hellip" => Some('…'),
                        "ndash" => Some('–'),
                        "mdash" => Some('—'),
                        "le" => Some('≤'),
                        "ge" => Some('≥'),
                        "ne" => Some('≠'),
                        "infin" => Some('∞'),
                        "alpha" => Some('α'),
                        "beta" => Some('β'),
                        "pi" => Some('π'),
                        "Omega" => Some('Ω'),
                        "larr" => Some('←'),
                        "rarr" => Some('→'),
                        _ => None,
                    }
                }?;
                Some((ch, end + 2))
            });
        match decoded {
            Some((ch, length)) => {
                out.push(ch);
                rest = &rest[length..];
            }
            None => {
                out.push('&');
                rest = &rest[1..];
            }
        }
    }
    out.push_str(rest);
    out
}
