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

/// A renderer emits its logical rows with terminators. Match the ordinary
/// console by appending a final newline only if the joined rows need one.
pub(super) fn with_console_lines(
    out: &mut dyn Write,
    render: impl FnOnce(&mut dyn Write) -> fmt::Result,
) -> fmt::Result {
    let mut console = ConsoleLines {
        out,
        pending_newline: false,
        ends_with_newline: false,
    };
    render(&mut console)?;
    if console.pending_newline && !console.ends_with_newline {
        console.out.write_char('\n')?;
    }
    Ok(())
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

pub(super) fn format_table<F>(
    rows: usize,
    cols: usize,
    indent: usize,
    min_width: usize,
    mut value_at: F,
) -> Vec<String>
where
    F: FnMut(usize, usize) -> String,
{
    let mut grid = vec![vec![String::new(); cols]; rows];
    let mut widths = vec![0usize; cols];

    for (c, column_width) in widths.iter_mut().enumerate().take(cols) {
        for (r, row) in grid.iter_mut().enumerate().take(rows) {
            let cell = value_at(r, c);
            let width = cell.chars().count();
            if width > *column_width {
                *column_width = width;
            }
            row[c] = cell;
        }
        if *column_width < min_width {
            *column_width = min_width;
        }
    }

    let mut lines = Vec::with_capacity(rows);
    for row in grid.iter().take(rows) {
        let mut line = String::new();
        if indent > 0 {
            line.extend(std::iter::repeat_n(' ', indent));
        }
        for (c, cell) in row.iter().enumerate().take(cols) {
            if c > 0 {
                line.push_str("  ");
            }
            let width = widths.get(c).copied().unwrap_or(min_width);
            line.push_str(&format!("{cell:<width$}"));
        }
        let trimmed = line.trim_end().to_string();
        lines.push(trimmed);
    }
    lines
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
    match value {
        IntValue::I8(v) => write!(out, "{v}"),
        IntValue::I16(v) => write!(out, "{v}"),
        IntValue::I32(v) => write!(out, "{v}"),
        IntValue::I64(v) => write!(out, "{v}"),
        IntValue::U8(v) => write!(out, "{v}"),
        IntValue::U16(v) => write!(out, "{v}"),
        IntValue::U32(v) => write!(out, "{v}"),
        IntValue::U64(v) => write!(out, "{v}"),
    }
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

pub(super) fn write_double_quoted(out: &mut dyn Write, text: &str) -> fmt::Result {
    out.write_char('"')?;
    for (index, part) in text.split('"').enumerate() {
        if index != 0 {
            out.write_str("\"\"")?;
        }
        out.write_str(part)?;
    }
    out.write_char('"')
}

pub(super) fn write_dimensions(out: &mut dyn Write, shape: &[usize]) -> fmt::Result {
    match shape {
        [] => out.write_str("1x1"),
        [column] => write!(out, "1x{column}"),
        _ => {
            for (axis, dimension) in shape.iter().enumerate() {
                if axis != 0 {
                    out.write_char('x')?;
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
