use super::*;
use std::fmt::{self, Write};

fn char_row_to_string(array: &CharArray, row: usize) -> String {
    let mut text = String::new();
    write_char_row(&mut text, array, row, false).expect("writing a valid char array to a String");
    text
}

fn write_char_row(out: &mut dyn Write, array: &CharArray, row: usize, quoted: bool) -> fmt::Result {
    let start = row.checked_mul(array.cols).ok_or(fmt::Error)?;
    let end = start.checked_add(array.cols).ok_or(fmt::Error)?;
    let units = array.data().get(start..end).ok_or(fmt::Error)?;
    let mut index = 0;
    while index < units.len() {
        let raw = units[index].raw();
        if (0xD800..=0xDBFF).contains(&raw) && index + 1 < units.len() {
            let low = units[index + 1].raw();
            if (0xDC00..=0xDFFF).contains(&low) {
                let scalar = 0x1_0000 + (((raw as u32 - 0xD800) << 10) | (low as u32 - 0xDC00));
                out.write_char(char::from_u32(scalar).expect("validated UTF-16 surrogate pair"))?;
                index += 2;
                continue;
            }
        }
        if quoted && raw == u16::from(b'\'') {
            out.write_str("''")?;
        } else if let Some(character) = char::from_u32(raw as u32) {
            out.write_char(character)?;
        } else {
            write!(out, "\\u{raw:04X}")?;
        }
        index += 1;
    }
    Ok(())
}

pub(super) fn format_char_array(array: &CharArray, mode: RenderMode) -> Vec<String> {
    if array.rows == 0 || array.cols == 0 {
        return match mode {
            RenderMode::TopLevel => Vec::new(),
            RenderMode::Nested => vec!["''".to_string()],
        };
    }
    let mut lines: Vec<String> = (0..array.rows)
        .map(|row| char_row_to_string(array, row))
        .collect();
    if matches!(mode, RenderMode::Nested) {
        lines = lines
            .into_iter()
            .map(|line| format!("'{}'", line.replace('\'', "''")))
            .collect();
    }
    lines
}

fn render_string_element(value: &runmat_value::StringElement) -> String {
    let mut text = String::new();
    write_string_element(&mut text, value).expect("writing to a String");
    text
}

pub(crate) fn write_string_element(
    out: &mut dyn Write,
    value: &runmat_value::StringElement,
) -> fmt::Result {
    match value.as_str() {
        Some(text) => write_double_quoted(out, text),
        None => out.write_str(MISSING_STRING_TEXT),
    }
}

struct StringRows<'a> {
    values: &'a [runmat_value::StringElement],
    rows: usize,
    columns: usize,
}

impl<'a> StringRows<'a> {
    fn from_array(array: &'a StringArray) -> Self {
        let (rows, columns) = match &array.shape[..] {
            [] => (1, 1),
            [columns] => (1, *columns),
            [rows, columns, ..] => (*rows, *columns),
        };
        Self {
            values: array.data(),
            rows,
            columns,
        }
    }

    fn is_empty(&self) -> bool {
        self.rows == 0 || self.columns == 0
    }

    fn grid(&self) -> LeftGrid {
        LeftGrid {
            rows: self.rows,
            columns: self.columns,
            indent: 0,
            gap: 2,
        }
    }

    fn write_cell(&self, out: &mut dyn Write, row: usize, column: usize) -> fmt::Result {
        let index = column
            .checked_mul(self.rows)
            .and_then(|start| start.checked_add(row))
            .ok_or(fmt::Error)?;
        write_string_element(out, self.values.get(index).ok_or(fmt::Error)?)
    }
}

pub(super) fn format_string_array(array: &StringArray, mode: RenderMode) -> Vec<String> {
    let shape = canonical_dims(&array.shape);
    let total = array.data().len();
    if matches!(mode, RenderMode::Nested) {
        if total == 0 {
            return vec![format!("{} string array", dims_to_string(&shape))];
        }
        if total == 1 {
            return vec![render_string_element(&array.data()[0])];
        }
        return vec![format!("[{} string]", dims_to_string(&shape))];
    }

    let rows = StringRows::from_array(array);
    if rows.is_empty() {
        return Vec::new();
    }
    if shape.len() > 2 {
        return vec![format!("{} string array", dims_to_string(&shape))];
    }
    string_lines(&rows, 0, 2)
}

pub(crate) fn statement_strings(array: &StringArray) -> Vec<String> {
    string_lines(&StringRows::from_array(array), 4, 4)
}

fn string_lines(rows: &StringRows<'_>, indent: usize, gap: usize) -> Vec<String> {
    LeftGrid {
        indent,
        gap,
        ..rows.grid()
    }
    .lines(&|out, row, column| rows.write_cell(out, row, column))
}

pub(crate) enum TextPreview<'a> {
    Scalar(&'a str),
    Char(&'a CharArray),
    String(&'a StringArray),
}

impl<'a> TextPreview<'a> {
    pub(crate) fn from_value(value: &'a Value) -> Option<Self> {
        match value {
            Value::String(runmat_value::StringElement::Text(text)) => Some(Self::Scalar(text)),
            Value::CharArray(value) => Some(Self::Char(value)),
            Value::StringArray(value) => Some(Self::String(value)),
            _ => None,
        }
    }

    pub(crate) fn scratch_columns(&self) -> usize {
        match self {
            Self::String(array) if array.shape.len() <= 2 => {
                let rows = StringRows::from_array(array);
                if rows.is_empty() {
                    0
                } else {
                    rows.columns
                }
            }
            _ => 0,
        }
    }

    pub(super) fn write_preview(
        &self,
        out: &mut dyn Write,
        widths: &mut [usize],
        ending: PreviewEnding,
    ) -> fmt::Result {
        with_preview_lines(out, ending, |out| match self {
            Self::Scalar(text) => {
                for line in display_lines(text) {
                    out.write_str(line)?;
                    out.write_char('\n')?;
                }
                Ok(())
            }
            Self::Char(array) => {
                if array.cols != 0 {
                    for row in 0..array.rows {
                        write_char_row(out, array, row, false)?;
                        out.write_char('\n')?;
                    }
                }
                Ok(())
            }
            Self::String(array) => {
                let rows = StringRows::from_array(array);
                if rows.is_empty() {
                    return Ok(());
                }
                if array.shape.len() > 2 {
                    write_dimensions(out, &array.shape)?;
                    return out.write_str(" string array\n");
                }
                let grid = rows.grid();
                let write = |out: &mut dyn Write, row, column| rows.write_cell(out, row, column);
                grid.prepare(widths, &write)?;
                for row in 0..rows.rows {
                    grid.write_row(out, row, widths, &write)?;
                    out.write_char('\n')?;
                }
                Ok(())
            }
        })
    }
}

// Resolve overrides asynchronously before passing text to the synchronous layout code.
pub(crate) async fn compact_lines(
    runtime: &crate::context::RuntimeContext,
    value: &Value,
) -> crate::BuiltinResult<Option<Vec<String>>> {
    use crate::builtins::io::display::compact_member;
    const LINE_WIDTH: usize = 80;
    match value {
        Value::Struct(fields) => {
            let width = struct_name_width(fields);
            let mut overrides = std::collections::BTreeMap::new();
            for (name, member) in &fields.fields {
                if let Some(text) =
                    compact_member(runtime, member, LINE_WIDTH.saturating_sub(width + 2)).await?
                {
                    overrides.insert(name, text);
                }
            }
            if overrides.is_empty() {
                return Ok(None);
            }
            let mut lines = Vec::new();
            for (name, member) in &fields.fields {
                if let Some(text) = overrides.get(name) {
                    lines.push(format!("{name:>width$}: {text}"));
                } else {
                    append_member_lines(&mut lines, &format!("{name:>width$}"), member);
                }
            }
            Ok(Some(lines))
        }
        Value::Cell(cell) if cell.shape.len() <= 2 && cell.cols > 0 => {
            let mut overrides = std::collections::BTreeMap::new();
            for (index, member) in cell.data().iter().enumerate() {
                if let Some(text) =
                    compact_member(runtime, member, (LINE_WIDTH / cell.cols).saturating_sub(2))
                        .await?
                {
                    overrides.insert(index, text);
                }
            }
            if overrides.is_empty() {
                return Ok(None);
            }
            let mut contents = Vec::new();
            for (index, member) in cell.data().iter().enumerate() {
                if let Some(text) = overrides.remove(&index) {
                    contents.push(text);
                } else {
                    let mut text = String::new();
                    if write_cell_element(&mut text, member, get_display_presentation()).is_err() {
                        return Ok(None);
                    }
                    text.pop();
                    text.remove(0);
                    contents.push(text);
                }
            }
            Ok(Some(layout_cell_contents(cell.rows, cell.cols, &contents)))
        }
        _ => Ok(None),
    }
}
pub(super) fn format_struct(struct_value: &StructValue) -> Vec<String> {
    if struct_value.fields.is_empty() {
        return vec!["struct with no fields.".to_string()];
    }
    // Field names are right-aligned so the colons line up, as the struct
    // display in the MATLAB documentation prints them ("Create Scalar
    // Structure": `   name: 'John Doe'` above `billing: 127`).
    let width = struct_name_width(struct_value);
    let mut lines = Vec::new();
    for (name, field_value) in &struct_value.fields {
        append_member_lines(&mut lines, &format!("{name:>width$}"), field_value);
    }
    lines
}

/// Width of the longest field name, in characters.
fn struct_name_width(struct_value: &StructValue) -> usize {
    struct_value
        .fields
        .keys()
        .map(|name| name.chars().count())
        .max()
        .unwrap_or(0)
}

/// Shared member-value layout for stored struct fields and admitted object
/// properties. This formats an already-read value; it grants no member access.
pub(super) fn append_member_lines(lines: &mut Vec<String>, name: &str, value: &Value) {
    if let Some(preview) = NestedMember::new(value) {
        let presentation = get_display_presentation();
        for row in 0..preview.rows() {
            let mut line = String::new();
            preview
                .write_member_line(&mut line, name, 0, row, presentation)
                .expect("writing a valid stored member to a String");
            lines.push(line);
        }
        return;
    }
    let rendered = render_value(value, RenderMode::Nested);
    if let Some((first, rest)) = rendered.split_first() {
        lines.push(format!(
            "{:indent$}{}: {}",
            "",
            name,
            first,
            indent = STRUCT_FIELD_INDENT
        ));
        for continuation in rest {
            lines.push(format!(
                "{:indent$}{}",
                "",
                continuation,
                indent = STRUCT_CONTINUATION_INDENT
            ));
        }
    } else {
        lines.push(format!(
            "{:indent$}{}: []",
            "",
            name,
            indent = STRUCT_FIELD_INDENT
        ));
    }
}

/// Borrow an already-read member whose ordinary nested representation can
/// be rendered without temporary strings or invoking a user formatter.
pub(super) struct NestedMember<'a>(&'a Value);

impl<'a> NestedMember<'a> {
    pub(super) fn new(value: &'a Value) -> Option<Self> {
        match value {
            Value::Num(_)
            | Value::Int(_)
            | Value::Bool(_)
            | Value::Complex(..)
            | Value::Tensor(_)
            | Value::ComplexTensor(_)
            | Value::LogicalArray(_)
            | Value::SparseTensor(_)
            | Value::String(_)
            | Value::StringArray(_)
            | Value::CharArray(_)
            | Value::Struct(_)
            | Value::StructArray(_)
            | Value::Cell(_)
            | Value::ObjectArray(_)
            | Value::SymbolicArray(_)
            | Value::GpuTensor(_) => Some(Self(value)),
            _ => None,
        }
    }

    pub(super) fn rows(&self) -> usize {
        match self.0 {
            Value::CharArray(array) if array.cols != 0 => array.rows.max(1),
            _ => 1,
        }
    }

    pub(super) fn write_member_line(
        &self,
        out: &mut dyn Write,
        name: &str,
        width: usize,
        row: usize,
        presentation: runmat_value::DisplayPresentation,
    ) -> fmt::Result {
        if row == 0 {
            write_spaces(out, STRUCT_FIELD_INDENT)?;
            write!(out, "{name:>width$}: ")?;
        } else {
            write_spaces(out, STRUCT_CONTINUATION_INDENT)?;
        }
        let mode = presentation.numeric;
        match self.0 {
            Value::Num(value) => runmat_value::write_number(out, *value, mode),
            Value::Int(value) => write_int(out, value, mode),
            Value::Bool(value) => out.write_str(presentation.logical(*value)),
            Value::Complex(re, im) => runmat_value::write_complex_number(out, *re, *im, mode),
            Value::Tensor(tensor) => match tensor::tensor_element_len(tensor) {
                0 => out.write_str("[]"),
                1 => {
                    let scalar = tensor.numeric_value_at(0).ok_or(fmt::Error)?;
                    match scalar.into_int_value() {
                        Some(value) => write_int(out, &value, mode),
                        None => runmat_value::write_number(out, scalar.materialize_f64(), mode),
                    }
                }
                _ => write_shaped_summary(out, tensor.shape(), tensor.numeric_dtype().class_name()),
            },
            Value::ComplexTensor(tensor) => match tensor::complex_tensor_element_len(tensor) {
                0 => out.write_str("[]"),
                1 => tensor.write_element(out, 0, mode),
                _ => {
                    let class = tensor
                        .integer_storage()
                        .as_ref()
                        .map_or("double", |storage| storage.class_name());
                    out.write_char('[')?;
                    write_dimensions(out, tensor.shape())?;
                    write!(out, " complex {class}]")
                }
            },
            Value::LogicalArray(array) => match array.data.as_slice() {
                [] => out.write_str("[]"),
                [flag] => out.write_str(presentation.logical(*flag != 0)),
                _ => write_shaped_summary(out, &array.shape, "logical"),
            },
            Value::SparseTensor(array) => write!(
                out,
                "<sparse {}×{} {} nnz={}>",
                array.rows,
                array.cols,
                array.class_name(),
                array.nnz()
            ),
            Value::String(text) => write_string_element(out, text),
            Value::StringArray(array) => match array.data() {
                [] => {
                    write_dimensions(out, &array.shape)?;
                    out.write_str(" string array")
                }
                [text] => write_string_element(out, text),
                _ => write_shaped_summary(out, &array.shape, "string"),
            },
            Value::CharArray(array) if array.rows == 0 || array.cols == 0 => out.write_str("''"),
            Value::CharArray(array) => {
                out.write_char('\'')?;
                write_char_row(out, array, row, true)?;
                out.write_char('\'')
            }
            Value::Struct(_) => out.write_str("[1×1 struct]"),
            Value::StructArray(array) => write!(out, "{array}"),
            Value::Cell(array) => write_nested_cell_summary(out, &array.shape),
            // A nested object array member shows its size and full class
            // name in brackets: `Tasks: [1×1 matlab.buildtool.Task]`.
            Value::ObjectArray(array) => {
                out.write_char('[')?;
                write_dimensions_separated(out, array.shape(), '×')?;
                write!(out, " {}]", array.class_name().display_name())
            }
            Value::SymbolicArray(array) => write_shaped_summary(out, &array.shape, "sym"),
            Value::GpuTensor(_) => out.write_str("gpuArray"),
            _ => Err(fmt::Error),
        }
    }
}

pub(crate) struct StructPreview<'a>(&'a StructValue);

impl<'a> StructPreview<'a> {
    pub(super) fn new(value: &'a StructValue) -> Option<Self> {
        value
            .fields
            .values()
            .all(|member| NestedMember::new(member).is_some())
            .then_some(Self(value))
    }

    pub(super) fn write_preview(
        &self,
        out: &mut dyn Write,
        presentation: runmat_value::DisplayPresentation,
        ending: PreviewEnding,
    ) -> fmt::Result {
        if self.0.fields.is_empty() {
            return out.write_str("struct with no fields.\n");
        }
        let width = struct_name_width(self.0);
        with_preview_lines(out, ending, |out| {
            for (name, value) in &self.0.fields {
                let member = NestedMember::new(value).ok_or(fmt::Error)?;
                for row in 0..member.rows() {
                    member.write_member_line(out, name, width, row, presentation)?;
                    out.write_char('\n')?;
                }
            }
            Ok(())
        })
    }
}

pub(super) fn format_cell(cell: &CellArray) -> Vec<String> {
    let rows = cell.rows;
    let cols = cell.cols;
    if rows == 0 || cols == 0 {
        return Vec::new();
    }
    if cell.shape.len() > 2 {
        return vec![format!(
            "{} cell",
            dims_to_string(&canonical_dims(&cell.shape))
        )];
    }
    // MATLAB R2026 shows every element in braces, four spaces apart, and
    // pads inside the braces to the column width: numbers right-aligned
    // within their brackets, everything else left-aligned:
    //     {[   1]}    {'abc'     }
    //     {[1 2 3]}    {3×3 double}
    let presentation = get_display_presentation();
    let mut contents = Vec::with_capacity(rows.saturating_mul(cols));
    for row in 0..rows {
        for column in 0..cols {
            let mut text = String::new();
            let written = cell_at(cell, row, column)
                .and_then(|value| write_cell_element(&mut text, value, presentation));
            if written.is_err() {
                return Vec::new();
            }
            // Keep only the text inside the outer braces.
            text.pop();
            text.remove(0);
            contents.push(text);
        }
    }
    layout_cell_contents(rows, cols, &contents)
}
fn layout_cell_contents(rows: usize, cols: usize, contents: &[String]) -> Vec<String> {
    let width = |text: &String| text.chars().count();
    let widths: Vec<usize> = (0..cols)
        .map(|column| {
            (0..rows)
                .map(|row| width(&contents[row * cols + column]))
                .max()
                .unwrap_or(0)
        })
        .collect();
    (0..rows)
        .map(|row| {
            let mut line = " ".repeat(CELL_ROW_INDENT);
            for (column, column_width) in widths.iter().copied().enumerate() {
                if column > 0 {
                    line.push_str("    ");
                }
                let text = &contents[row * cols + column];
                let pad = " ".repeat(column_width - width(text));
                line.push('{');
                if is_bracketed_number(text) {
                    line.push('[');
                    line.push_str(&pad);
                    line.push_str(&text[1..]);
                } else {
                    line.push_str(text);
                    line.push_str(&pad);
                }
                line.push('}');
            }
            line
        })
        .collect()
}

/// `[1]`, `[-2.5000]`, `[1 2 3]`: numeric content, right-aligned in a column.
/// String elements (`["s"]`) and empty brackets stay left-aligned.
fn is_bracketed_number(text: &str) -> bool {
    text.len() > 2 && text.starts_with('[') && text.ends_with(']') && !text[1..].starts_with('"')
}

/// Width budgets for a real numeric or logical row shown inside a cell.
/// MATLAB (R2023b and later, `cell` reference page) shows as much of the row
/// as the display allows, then the size and class:
/// `{[1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 … ] (1×100 double)}`
/// (64 characters inside the braces). A row that fits is shown whole: the
/// `arrayfun` reference page shows ten 4-decimal values inline (71 characters
/// inside the braces). If the first element does not fit, the cell shows only
/// the size and class.
const INLINE_ROW_CHARACTERS: usize = 72;
const PARTIAL_ROW_CHARACTERS: usize = 66;

/// A real numeric or logical row vector written inline (whole, or partly with
/// its size and class), or None when not even the first element fits.
fn inline_numeric_row(
    value: &Value,
    presentation: runmat_value::DisplayPresentation,
) -> Option<String> {
    let mode = presentation.numeric;
    let mut items: Vec<String> = Vec::new();
    let mut width = 1; // "["
    let (count, class) = match value {
        Value::Tensor(tensor) => {
            let shape = tensor.shape();
            if shape.len() != 2 || shape[0] != 1 {
                return None;
            }
            (
                tensor::tensor_element_len(tensor),
                tensor.numeric_dtype().class_name(),
            )
        }
        Value::LogicalArray(logical) => {
            if logical.shape.len() != 2 || logical.shape[0] != 1 {
                return None;
            }
            (logical.data.len(), "logical")
        }
        _ => return None,
    };
    if count < 2 {
        return None;
    }
    for index in 0..count {
        let mut item = String::new();
        match value {
            Value::Tensor(tensor) => {
                let number = tensor.numeric_value_at(index)?;
                if let Some(integer) = number.into_int_value() {
                    write_int(&mut item, &integer, mode).ok()?;
                } else {
                    runmat_value::write_number(&mut item, number.materialize_f64(), mode).ok()?;
                }
            }
            Value::LogicalArray(logical) => {
                item.push_str(presentation.logical(logical.data[index] != 0));
            }
            _ => return None,
        }
        width += item.chars().count() + usize::from(index > 0);
        items.push(item);
        if width + 1 > INLINE_ROW_CHARACTERS {
            break;
        }
    }
    if items.len() == count && width < INLINE_ROW_CHARACTERS {
        return Some(format!("[{}]", items.join(" ")));
    }
    let suffix = format!(" … ] (1×{count} {class})");
    let suffix_width = suffix.chars().count();
    let mut shown = 0;
    let mut used = 1;
    for item in &items {
        let next = used + item.chars().count() + usize::from(shown > 0);
        if next + suffix_width > PARTIAL_ROW_CHARACTERS {
            break;
        }
        used = next;
        shown += 1;
    }
    (shown > 0).then(|| format!("[{}{suffix}", items[..shown].join(" ")))
}

fn cell_grid(cell: &CellArray, gap: usize) -> LeftGrid {
    LeftGrid {
        rows: cell.rows,
        columns: cell.cols,
        indent: CELL_ROW_INDENT,
        gap,
    }
}

/// `R×C class` inside a braced cell element.
fn write_class_summary(out: &mut dyn Write, shape: &[usize], label: &str) -> fmt::Result {
    write_dimensions_separated(out, shape, '×')?;
    write!(out, " {label}")
}

/// One element of a displayed cell array, as MATLAB R2026 shows it: scalars,
/// character rows and short numeric rows in full (`{[1]}`, `{'abc'}`,
/// `{["s"]}`, `{[1 2 3]}`), everything else as its size and class
/// (`{0×0 char}`, `{2×3 double}`, `{1×1 struct}`).
fn write_cell_element(
    out: &mut dyn Write,
    value: &Value,
    presentation: runmat_value::DisplayPresentation,
) -> fmt::Result {
    out.write_char('{')?;
    if let Some(row) = inline_numeric_row(value, presentation) {
        out.write_str(&row)?;
        return out.write_char('}');
    }
    match value {
        Value::Tensor(tensor) if tensor::tensor_element_len(tensor) != 1 => {
            let class_name = tensor
                .integer_storage()
                .map(IntegerStorage::class_name)
                .unwrap_or("double");
            write_class_summary(out, tensor.shape(), class_name)?
        }
        Value::ComplexTensor(tensor) if tensor::complex_tensor_element_len(tensor) != 1 => {
            let class_name = tensor
                .integer_storage()
                .as_ref()
                .map(|storage| storage.class_name())
                .unwrap_or("double");
            write_class_summary(out, tensor.shape(), class_name)?
        }
        Value::SparseTensor(sparse) => {
            write_class_summary(out, &[sparse.rows, sparse.cols], sparse.class_name())?
        }
        Value::LogicalArray(logical) if logical.data.len() != 1 => {
            write_class_summary(out, &logical.shape, "logical")?
        }
        Value::CharArray(array) if array.rows != 1 || array.cols == 0 => {
            write_class_summary(out, &[array.rows, array.cols], "char")?
        }
        Value::String(text) => {
            out.write_char('[')?;
            write_string_element(out, text)?;
            out.write_char(']')?
        }
        Value::StringArray(array) if array.data().len() == 1 => {
            out.write_char('[')?;
            write_string_element(out, &array.data()[0])?;
            out.write_char(']')?
        }
        Value::StringArray(array) => write_class_summary(out, &array.shape, "string")?,
        Value::SymbolicArray(array) if array.data().len() != 1 => {
            write_class_summary(out, &array.shape, "sym")?
        }
        Value::Struct(_) => write_class_summary(out, &[1, 1], "struct")?,
        Value::StructArray(array) => write_class_summary(out, array.shape(), "struct")?,
        Value::Cell(inner) => write_class_summary(out, &inner.shape, "cell")?,
        other => write_cell_summary(out, other, presentation)?,
    }
    out.write_char('}')
}

fn cell_at(cell: &CellArray, row: usize, column: usize) -> Result<&Value, fmt::Error> {
    let index = row
        .checked_mul(cell.cols)
        .and_then(|start| start.checked_add(column))
        .ok_or(fmt::Error)?;
    cell.data().get(index).ok_or(fmt::Error)
}

pub(crate) struct CellPreview<'a>(&'a CellArray);

impl<'a> CellPreview<'a> {
    pub(crate) fn new(cell: &'a CellArray) -> Option<Self> {
        // Arbitrary-precision symbolic formatting can allocate in the
        // dependency. Structural summaries of larger symbolic arrays do not.
        if cell.shape.len() <= 2
            && cell.data().iter().any(|value| match value {
                Value::Symbolic(_) | Value::OutputList(_) => true,
                Value::SymbolicArray(array) => array.data().len() == 1,
                _ => false,
            })
        {
            return None;
        }
        Some(Self(cell))
    }

    pub(crate) fn scratch_columns(&self) -> usize {
        if self.0.shape.len() <= 2 && self.0.rows != 0 {
            self.0.cols
        } else {
            0
        }
    }

    pub(super) fn write_preview(
        &self,
        out: &mut dyn Write,
        widths: &mut [usize],
        presentation: runmat_value::DisplayPresentation,
        ending: PreviewEnding,
    ) -> fmt::Result {
        let cell = self.0;
        with_preview_lines(out, ending, |out| {
            if cell.rows == 0 || cell.cols == 0 {
                return Ok(());
            }
            if cell.shape.len() > 2 {
                write_dimensions(out, &cell.shape)?;
                return out.write_str(" cell\n");
            }
            let grid = cell_grid(cell, 2);
            let render = |out: &mut dyn Write, row, column| {
                write_cell_summary(out, cell_at(cell, row, column)?, presentation)
            };
            grid.prepare(widths, &render)?;
            for row in 0..cell.rows {
                grid.write_row(out, row, widths, &render)?;
                out.write_char('\n')?;
            }
            Ok(())
        })
    }
}

/// A cell held inside a cell or a struct field shows its size in braces,
/// as the cell array display in the MATLAB documentation prints it
/// (`cell`, "Create Cell Array": `{3×1 cell}`; an empty one is `{0×0 cell}`).
pub(super) fn write_nested_cell_summary(out: &mut dyn Write, shape: &[usize]) -> fmt::Result {
    out.write_char('{')?;
    write_dimensions_separated(out, shape, '×')?;
    out.write_str(" cell}")
}

fn write_shaped_summary(out: &mut dyn Write, shape: &[usize], label: &str) -> fmt::Result {
    out.write_char('[')?;
    write_dimensions(out, shape)?;
    write!(out, " {label}]")
}

fn write_cell_summary(
    out: &mut dyn Write,
    value: &Value,
    presentation: runmat_value::DisplayPresentation,
) -> fmt::Result {
    let mode = presentation.numeric;
    match value {
        Value::Num(n) => {
            out.write_char('[')?;
            runmat_value::write_number(out, *n, mode)?;
            out.write_char(']')
        }
        Value::Int(i) => {
            out.write_char('[')?;
            write_int(out, i, mode)?;
            out.write_char(']')
        }
        Value::Bool(flag) => write!(out, "[{}]", presentation.logical(*flag)),
        Value::Complex(re, im) => {
            out.write_char('[')?;
            runmat_value::write_complex_number(out, *re, *im, mode)?;
            out.write_char(']')
        }
        Value::Tensor(tensor) => {
            let len = tensor::tensor_element_len(tensor);
            if len == 0 {
                out.write_str("[]")
            } else if len == 1 {
                out.write_char('[')?;
                let number = tensor.numeric_value_at(0).ok_or(fmt::Error)?;
                if let Some(integer) = number.into_int_value() {
                    write_int(out, &integer, mode)?;
                } else {
                    runmat_value::write_number(out, number.materialize_f64(), mode)?;
                }
                out.write_char(']')
            } else {
                let class_name = tensor
                    .integer_storage()
                    .map(IntegerStorage::class_name)
                    .unwrap_or("double");
                write_shaped_summary(out, tensor.shape(), class_name)
            }
        }
        Value::SparseTensor(sparse) => write!(
            out,
            "[{}×{} sparse {}]",
            sparse.rows,
            sparse.cols,
            sparse.class_name()
        ),
        Value::ComplexTensor(tensor) => {
            let len = tensor::complex_tensor_element_len(tensor);
            if len == 0 {
                out.write_str("[]")
            } else if len == 1 {
                out.write_char('[')?;
                tensor.write_element(out, 0, mode)?;
                out.write_char(']')
            } else {
                let class_name = tensor
                    .integer_storage()
                    .as_ref()
                    .map(|storage| storage.class_name())
                    .unwrap_or("double");
                out.write_char('[')?;
                write_dimensions(out, tensor.shape())?;
                write!(out, " complex {class_name}]")
            }
        }
        Value::LogicalArray(logical) => {
            if logical.data.is_empty() {
                out.write_str("[]")
            } else if logical.data.len() == 1 {
                write!(out, "[{}]", presentation.logical(logical.data[0] != 0))
            } else {
                write_shaped_summary(out, &logical.shape, "logical")
            }
        }
        Value::String(text) => write_string_element(out, text),
        Value::CharArray(array) => {
            if array.rows == 0 || array.cols == 0 {
                out.write_str("''")
            } else if array.rows == 1 {
                out.write_char('\'')?;
                write_char_row(out, array, 0, true)?;
                out.write_char('\'')
            } else {
                write_shaped_summary(out, &[array.rows, array.cols], "char")
            }
        }
        Value::StringArray(array) => {
            if array.data().is_empty() {
                write_dimensions(out, &array.shape)?;
                out.write_str(" string")
            } else if array.data().len() == 1 {
                write_string_element(out, &array.data()[0])
            } else {
                write_shaped_summary(out, &array.shape, "string")
            }
        }
        Value::Symbolic(expr) => write!(out, "{expr}"),
        Value::SymbolicArray(array) => {
            if array.data().is_empty() {
                out.write_str("[]")
            } else if array.data().len() == 1 {
                write!(out, "{}", array.data()[0])
            } else {
                write_shaped_summary(out, &array.shape, "sym")
            }
        }
        Value::Struct(_) => out.write_str("[1×1 struct]"),
        Value::StructArray(array) => write_shaped_summary(out, array.shape(), "struct"),
        Value::Cell(inner) => write_nested_cell_summary(out, &inner.shape),
        Value::ScopedFunctionHandle(_)
        | Value::FunctionHandle(_)
        | Value::ExternalFunctionHandle(_)
        | Value::MethodFunctionHandle(_)
        | Value::BoundFunctionHandle(_)
        | Value::Closure(_)
        | Value::ObjectArray(_)
        | Value::Object(_)
        | Value::HandleObject(_)
        | Value::Listener(_)
        | Value::ClassRef(_)
        | Value::MException(_)
        | Value::Future(_)
        | Value::Task(_)
        | Value::Pool(_)
        | Value::Job(_)
        | Value::Distributed(_)
        | Value::Composite(_)
        | Value::Foreign(_)
        | Value::OutputList(_) => write!(out, "{value}"),
        Value::GpuTensor(_) => out.write_str("gpuArray"),
    }
}
