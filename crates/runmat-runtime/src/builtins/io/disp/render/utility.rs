use super::*;
use std::fmt::{self, Write};

pub(super) fn write_spaces(out: &mut dyn Write, mut count: usize) -> fmt::Result {
    const BLOCK: &str = "                                                                ";
    while count >= BLOCK.len() {
        out.write_str(BLOCK)?;
        count -= BLOCK.len();
    }
    out.write_str(&BLOCK[..count])
}

#[derive(Clone, Copy)]
pub(super) enum PreviewEnding {
    Console,
    Capture,
}

/// A renderer emits its logical rows with terminators. Console emission
/// deduplicates a terminal newline already in its body; language capture
/// retains the terminator of every rendered row.
pub(super) fn with_preview_lines(
    out: &mut dyn Write,
    ending: PreviewEnding,
    render: impl FnOnce(&mut dyn Write) -> fmt::Result,
) -> fmt::Result {
    let mut console = ConsoleLines {
        out,
        pending_newline: false,
        ends_with_newline: false,
    };
    render(&mut console)?;
    if console.pending_newline
        && (matches!(ending, PreviewEnding::Capture) || !console.ends_with_newline)
    {
        console.out.write_char('\n')?;
    }
    Ok(())
}

/// Stream the equivalent of joining `str::lines()` and recording a console
/// line. A CRLF pair can span writes from an individual cell or row renderer.
pub(super) fn with_preview_text(
    out: &mut dyn Write,
    ending: PreviewEnding,
    render: impl FnOnce(&mut dyn Write) -> fmt::Result,
) -> fmt::Result {
    with_preview_lines(out, ending, |out| {
        let mut text = DisplayText {
            out,
            pending_cr: false,
            ends_with_newline: false,
            wrote_text: false,
        };
        render(&mut text)?;
        if text.pending_cr {
            text.out.write_char('\r')?;
            text.ends_with_newline = false;
        }
        if text.wrote_text && !text.ends_with_newline {
            text.out.write_char('\n')?;
        }
        Ok(())
    })
}

struct DisplayText<'a> {
    out: &'a mut dyn Write,
    pending_cr: bool,
    ends_with_newline: bool,
    wrote_text: bool,
}

impl Write for DisplayText<'_> {
    fn write_str(&mut self, mut text: &str) -> fmt::Result {
        if text.is_empty() {
            return Ok(());
        }
        self.wrote_text = true;
        if std::mem::take(&mut self.pending_cr) && !text.starts_with('\n') {
            self.out.write_char('\r')?;
        }
        self.ends_with_newline = text.ends_with('\n');
        while let Some(at) = text.find('\r') {
            self.out.write_str(&text[..at])?;
            text = &text[(at + 1)..];
            if text.is_empty() {
                self.pending_cr = true;
                return Ok(());
            }
            if !text.starts_with('\n') {
                self.out.write_char('\r')?;
            }
        }
        self.out.write_str(text)
    }
}

struct ConsoleLines<'a> {
    out: &'a mut dyn Write,
    pending_newline: bool,
    ends_with_newline: bool,
}

impl Write for ConsoleLines<'_> {
    fn write_str(&mut self, text: &str) -> fmt::Result {
        if text.is_empty() {
            return Ok(());
        }
        if self.pending_newline {
            self.out.write_char('\n')?;
            self.ends_with_newline = true;
        }
        self.pending_newline = text.ends_with('\n');
        let body = text.strip_suffix('\n').unwrap_or(text);
        if !body.is_empty() {
            self.out.write_str(body)?;
            self.ends_with_newline = body.ends_with('\n');
        }
        Ok(())
    }
}

pub(super) fn format_int(value: &IntValue) -> String {
    let mut text = String::new();
    write_int(&mut text, value, get_display_format()).expect("writing to a String");
    text
}

pub(super) fn write_int(
    out: &mut dyn std::fmt::Write,
    value: &IntValue,
    mode: FormatMode,
) -> std::fmt::Result {
    if mode == FormatMode::Hex {
        return match value {
            IntValue::I8(value) => write!(out, "{:02x}", *value as u8),
            IntValue::I16(value) => write!(out, "{:04x}", *value as u16),
            IntValue::I32(value) => write!(out, "{:08x}", *value as u32),
            IntValue::I64(value) => write!(out, "{:016x}", *value as u64),
            IntValue::U8(value) => write!(out, "{value:02x}"),
            IntValue::U16(value) => write!(out, "{value:04x}"),
            IntValue::U32(value) => write!(out, "{value:08x}"),
            IntValue::U64(value) => write!(out, "{value:016x}"),
        };
    }
    value.write_decimal(out)
}

pub(super) fn format_scalar_number(value: f64) -> String {
    format!("{}", Value::Num(value))
}

pub(super) fn split_lines(text: &str) -> Vec<String> {
    display_lines(text).map(str::to_owned).collect()
}

pub(super) fn display_lines(text: &str) -> impl Iterator<Item = &str> {
    text.is_empty()
        .then_some("")
        .into_iter()
        .chain(text.lines())
}

pub(super) fn single_display_line(text: &str) -> Option<&str> {
    let mut lines = display_lines(text);
    let first = lines.next()?;
    lines.next().is_none().then_some(first)
}

pub(super) fn quote_double(text: &str) -> String {
    let mut quoted = String::new();
    write_double_quoted(&mut quoted, text).expect("writing to a String");
    quoted
}

/// MATLAB displays a string between double quotes without escaping the
/// quotes it contains: "say "hi"" (formattedDisplayText.html shows a string
/// holding "Rivera" this way).
pub(super) fn write_double_quoted(out: &mut dyn Write, text: &str) -> fmt::Result {
    out.write_char('"')?;
    out.write_str(text)?;
    out.write_char('"')
}

pub(super) fn write_dimensions(out: &mut dyn Write, shape: &[usize]) -> fmt::Result {
    write_dimensions_separated(out, shape, 'x')
}

pub(super) fn write_dimensions_separated(
    out: &mut dyn Write,
    shape: &[usize],
    separator: char,
) -> fmt::Result {
    match shape {
        [] => write!(out, "1{separator}1"),
        [column] => write!(out, "1{separator}{column}"),
        _ => {
            for (axis, dimension) in shape.iter().enumerate() {
                if axis != 0 {
                    out.write_char(separator)?;
                }
                write!(out, "{dimension}")?;
            }
            Ok(())
        }
    }
}

pub(super) fn canonical_dims(shape: &[usize]) -> Vec<usize> {
    match shape.len() {
        0 => vec![1, 1],
        1 => vec![1, shape[0]],
        _ => shape.to_vec(),
    }
}

pub(super) fn dims_to_string(dims: &[usize]) -> String {
    if dims.is_empty() {
        return "0x0".to_string();
    }
    dims.iter()
        .map(|d| d.to_string())
        .collect::<Vec<_>>()
        .join("x")
}
