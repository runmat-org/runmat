use super::*;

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

fn display_lines(text: &str) -> impl Iterator<Item = &str> {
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
    let escaped = text.replace('"', "\"\"");
    format!("\"{escaped}\"")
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
