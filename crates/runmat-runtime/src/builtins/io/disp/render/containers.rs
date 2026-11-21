use super::*;
use std::fmt::{self, Write};

fn char_row_to_string(array: &CharArray, row: usize) -> String {
    let mut text = String::new();
    write_char_row(&mut text, array, row).expect("writing a valid char array to a String");
    text
}

fn write_char_row(out: &mut dyn Write, array: &CharArray, row: usize) -> fmt::Result {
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
        if let Some(character) = char::from_u32(raw as u32) {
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

fn write_string_element(out: &mut dyn Write, value: &runmat_value::StringElement) -> fmt::Result {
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

    fn width(value: &runmat_value::StringElement) -> Result<usize, fmt::Error> {
        match value.as_str() {
            Some(text) => text.chars().try_fold(2usize, |width, character| {
                width
                    .checked_add(1 + usize::from(character == '"'))
                    .ok_or(fmt::Error)
            }),
            None => Ok(MISSING_STRING_TEXT.len()),
        }
    }

    fn prepare(&self, widths: &mut [usize]) -> fmt::Result {
        if widths.len() != self.columns
            || self.rows.checked_mul(self.columns) != Some(self.values.len())
        {
            return Err(fmt::Error);
        }
        for (column, width) in widths.iter_mut().enumerate() {
            *width = 1;
            let start = column * self.rows;
            for value in &self.values[start..start + self.rows] {
                *width = (*width).max(Self::width(value)?);
            }
        }
        Ok(())
    }

    fn write_row(&self, out: &mut dyn Write, row: usize, widths: &[usize]) -> fmt::Result {
        for (column, width) in widths.iter().copied().enumerate() {
            let value = &self.values[column * self.rows + row];
            write_string_element(out, value)?;
            if column + 1 < widths.len() {
                let spaces = width.checked_sub(Self::width(value)?).ok_or(fmt::Error)?;
                write_spaces(out, spaces)?;
                out.write_str("  ")?;
            }
        }
        Ok(())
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
    let mut widths = vec![0; rows.columns];
    rows.prepare(&mut widths)
        .expect("valid string array storage");
    (0..rows.rows)
        .map(|row| {
            let mut text = String::new();
            rows.write_row(&mut text, row, &widths)
                .expect("writing to a String");
            text
        })
        .collect()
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

    pub(crate) fn write_console(&self, out: &mut dyn Write, widths: &mut [usize]) -> fmt::Result {
        with_console_lines(out, |out| match self {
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
                        write_char_row(out, array, row)?;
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
                rows.prepare(widths)?;
                for row in 0..rows.rows {
                    rows.write_row(out, row, widths)?;
                    out.write_char('\n')?;
                }
                Ok(())
            }
        })
    }
}

pub(super) fn format_struct(struct_value: &StructValue) -> Vec<String> {
    if struct_value.fields.is_empty() {
        return vec!["struct with no fields.".to_string()];
    }
    let mut lines = Vec::new();
    for (name, field_value) in &struct_value.fields {
        append_member_lines(&mut lines, name, field_value);
    }
    lines
}

/// Shared member-value layout for stored struct fields and admitted object
/// properties. This formats an already-read value; it grants no member access.
pub(super) fn append_member_lines(lines: &mut Vec<String>, name: &str, value: &Value) {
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
    format_table(rows, cols, CELL_ROW_INDENT, 1, |r, c| {
        let idx = r * cols + c;
        let handle = cell.data()[idx].clone();
        let value = handle;
        summarize_for_cell(&value)
    })
}

pub(super) fn summarize_for_cell(value: &Value) -> String {
    match value {
        Value::Num(n) => format!("[{}]", format_scalar_number(*n)),
        Value::Int(i) => format!("[{}]", format_int(i)),
        Value::Bool(flag) => format!("[{}]", get_display_presentation().logical(*flag)),
        Value::Complex(re, im) => format!("[{}]", Value::Complex(*re, *im)),
        Value::Tensor(tensor) => {
            let len = tensor::tensor_element_len(tensor);
            if len == 0 {
                "[]".to_string()
            } else if len == 1 {
                format!("[{}]", format_tensor_value(tensor, 0))
            } else {
                let class_name = tensor
                    .integer_storage()
                    .map(IntegerStorage::class_name)
                    .unwrap_or("double");
                format!(
                    "[{} {class_name}]",
                    dims_to_string(&canonical_dims(tensor.shape())),
                )
            }
        }
        Value::SparseTensor(sparse) => format!(
            "[{} sparse {}]",
            dims_to_string(&[sparse.rows, sparse.cols]),
            sparse.class_name()
        ),
        Value::ComplexTensor(tensor) => {
            let len = tensor::complex_tensor_element_len(tensor);
            if len == 0 {
                "[]".to_string()
            } else if len == 1 {
                format!("[{}]", tensor.format_element(0))
            } else {
                let class_name = tensor
                    .integer_storage()
                    .as_ref()
                    .map(|storage| storage.class_name())
                    .unwrap_or("double");
                format!(
                    "[{} complex {}]",
                    dims_to_string(&canonical_dims(tensor.shape())),
                    class_name
                )
            }
        }
        Value::LogicalArray(logical) => {
            if logical.data.is_empty() {
                "[]".to_string()
            } else if logical.data.len() == 1 {
                format!(
                    "[{}]",
                    get_display_presentation().logical(logical.data[0] != 0)
                )
            } else {
                format!(
                    "[{} logical]",
                    dims_to_string(&canonical_dims(&logical.shape))
                )
            }
        }
        Value::String(text) => render_string_element(text),
        Value::CharArray(array) => {
            if array.rows == 0 || array.cols == 0 {
                "''".to_string()
            } else if array.rows == 1 {
                format!("'{}'", char_row_to_string(array, 0).replace('\'', "''"))
            } else {
                format!("[{} char]", dims_to_string(&[array.rows, array.cols]))
            }
        }
        Value::StringArray(array) => {
            if array.data().is_empty() {
                format!("{} string", dims_to_string(&canonical_dims(&array.shape)))
            } else if array.data().len() == 1 {
                render_string_element(&array.data()[0])
            } else {
                format!("[{} string]", dims_to_string(&canonical_dims(&array.shape)))
            }
        }
        Value::Symbolic(expr) => expr.to_string(),
        Value::SymbolicArray(array) => {
            if array.data().is_empty() {
                "[]".to_string()
            } else if array.data().len() == 1 {
                array.data()[0].to_string()
            } else {
                format!("[{} sym]", dims_to_string(&canonical_dims(&array.shape)))
            }
        }
        Value::Struct(_) => "[1x1 struct]".to_string(),
        Value::StructArray(array) => format!(
            "[{} struct]",
            dims_to_string(&canonical_dims(array.shape()))
        ),
        Value::Cell(inner) => format!("[{} cell]", dims_to_string(&canonical_dims(&inner.shape))),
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
        | Value::OutputList(_) => value.to_string(),
        Value::GpuTensor(_) => "gpuArray".to_string(),
    }
}
