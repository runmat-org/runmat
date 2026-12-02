//! Placeholders inside text, one syntax in every file type: `"PART {part_number} REV
//! {revision}"` in a drawing note, `"{reference}"` on a footprint's fabrication layer. `{{` and
//! `}}` write a literal brace.
//!
//! The board exchange format writes `${REFERENCE}`; its importer and exporter translate at the
//! boundary ([`from_exchange`], [`to_exchange`]), so a RunMat file never holds that form.

/// The field names a text's placeholders name, in order.
pub fn fields(text: &str) -> Vec<&str> {
    let mut out = Vec::new();
    walk(text, |piece| {
        if let Piece::Field(name) = piece {
            out.push(name);
        }
    });
    out
}

/// `text` with each placeholder replaced by `value(field)`; a field with no value stays as
/// written, and `{{`/`}}` become single braces.
pub fn fill(text: &str, value: impl Fn(&str) -> Option<String>) -> String {
    let mut out = String::new();
    walk(text, |piece| match piece {
        Piece::Text(t) => out.push_str(t),
        Piece::Field(name) => match value(name) {
            Some(v) => out.push_str(&v),
            None => {
                out.push('{');
                out.push_str(name);
                out.push('}');
            }
        },
    });
    out
}

/// A board exchange text (`${REFERENCE}`, `${VALUE}`, a footprint property `${MPN}`) in the
/// placeholder syntax: `{reference}`, `{value}`, `{mpn}`. A literal brace is escaped.
pub fn from_exchange(text: &str) -> String {
    let mut out = String::new();
    let mut rest = text;
    while !rest.is_empty() {
        if let Some(after) = rest.strip_prefix("${") {
            if let Some(end) = after.find('}') {
                out.push('{');
                out.push_str(&after[..end].to_ascii_lowercase());
                out.push('}');
                rest = &after[end + 1..];
                continue;
            }
        }
        let c = rest.chars().next().unwrap_or_default();
        match c {
            '{' => out.push_str("{{"),
            '}' => out.push_str("}}"),
            _ => out.push(c),
        }
        rest = &rest[c.len_utf8()..];
    }
    out
}

/// The exchange form of a text: `{reference}` as `${REFERENCE}`, `{{` as `{`.
pub fn to_exchange(text: &str) -> String {
    let mut out = String::new();
    walk(text, |piece| match piece {
        Piece::Text(t) => out.push_str(t),
        Piece::Field(name) => {
            out.push_str("${");
            out.push_str(&name.to_ascii_uppercase());
            out.push('}');
        }
    });
    out
}

enum Piece<'a> {
    Text(&'a str),
    Field(&'a str),
}

/// The text's literal runs (escapes undone) and its fields, in order. An unclosed `{` is text.
fn walk<'a>(text: &'a str, mut visit: impl FnMut(Piece<'a>)) {
    let mut rest = text;
    while let Some(i) = rest.find(['{', '}']) {
        visit(Piece::Text(&rest[..i]));
        let tail = &rest[i..];
        if tail.starts_with("{{") || tail.starts_with("}}") {
            visit(Piece::Text(&tail[..1]));
            rest = &tail[2..];
        } else if let (true, Some(end)) = (tail.starts_with('{'), tail.find('}')) {
            visit(Piece::Field(&tail[1..end]));
            rest = &tail[end + 1..];
        } else {
            visit(Piece::Text(&tail[..1]));
            rest = &tail[1..];
        }
    }
    visit(Piece::Text(rest));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fields_fill_and_escapes() {
        let text = "PART {part_number} REV {revision} {{literal}}";
        assert_eq!(fields(text), ["part_number", "revision"]);
        let filled = fill(text, |f| (f == "part_number").then(|| "BR-100".to_owned()));
        assert_eq!(filled, "PART BR-100 REV {revision} {literal}");
    }

    #[test]
    fn the_exchange_form_translates_both_ways() {
        assert_eq!(from_exchange("${REFERENCE}"), "{reference}");
        assert_eq!(from_exchange("R{1} ${VALUE}"), "R{{1}} {value}");
        assert_eq!(to_exchange("R{{1}} {value}"), "R{1} ${VALUE}");
        for text in ["${REFERENCE}", "x ${MPN} {y}", "plain"] {
            assert_eq!(to_exchange(&from_exchange(text)), text);
        }
    }
}
