use super::*;

const MISSING_STRING_TEXT: &str = "<missing>";

pub(crate) enum DisplayAtom<'a> {
    Text(&'a str),
    Float(f64),
    Single(f32),
    Integer(IntValue),
    Complex(f64, f64),
}

impl DisplayAtom<'_> {
    /// `disp` of a double or single scalar uses the array field width
    /// (`disp(pi)` is `    3.1416`); other atoms print as written.
    pub(crate) fn write_top_level(
        &self,
        writer: &mut dyn std::fmt::Write,
        mode: FormatMode,
    ) -> std::fmt::Result {
        let scalar = match self {
            Self::Float(number) => runmat_value::NumericScalar::F64(*number),
            Self::Single(number) => runmat_value::NumericScalar::F32(*number),
            _ => return self.write(writer, mode),
        };
        match numeric_grid::FloatLayout::measure(std::iter::once(scalar), mode) {
            Some(layout) => layout.write_padded(writer, scalar, mode),
            None => self.write(writer, mode),
        }
    }

    pub(crate) fn write(
        &self,
        writer: &mut dyn std::fmt::Write,
        mode: FormatMode,
    ) -> std::fmt::Result {
        match self {
            Self::Text(line) => writer.write_str(line),
            Self::Float(number) => runmat_value::write_number(writer, *number, mode),
            Self::Single(number) => runmat_value::write_single_number(writer, *number, mode),
            Self::Integer(number) => write_int(writer, number, mode),
            Self::Complex(real, imaginary) => {
                runmat_value::write_complex_number(writer, *real, *imaginary, mode)
            }
        }
    }
}

pub(crate) fn display_atom(
    value: &Value,
    presentation: runmat_value::DisplayPresentation,
) -> Option<DisplayAtom<'_>> {
    if let Some(line) = borrowed_capture_line(value, presentation) {
        return Some(DisplayAtom::Text(line));
    }
    Some(match value {
        Value::Num(number) => DisplayAtom::Float(*number),
        Value::Int(number) => DisplayAtom::Integer(number.clone()),
        Value::Complex(real, imaginary) => DisplayAtom::Complex(*real, *imaginary),
        Value::Tensor(tensor)
            if tensor.shape().len() <= 2 && tensor::tensor_element_len(tensor) == 1 =>
        {
            let number = tensor.numeric_value_at(0)?;
            match number.into_int_value() {
                Some(integer) => DisplayAtom::Integer(integer),
                None => match number {
                    runmat_value::NumericScalar::F32(single) => DisplayAtom::Single(single),
                    other => DisplayAtom::Float(other.materialize_f64()),
                },
            }
        }
        _ => return None,
    })
}

pub(crate) enum FinitePreview<'a> {
    Atom(DisplayAtom<'a>),
    Dense(DenseDisplayGrid<'a>),
    Sparse(&'a runmat_value::SparseTensor),
    Text(TextPreview<'a>),
    Cell(CellPreview<'a>),
    Table(crate::builtins::table::ManagedTablePreview<'a>),
    Datetime(crate::builtins::datetime::DatetimeTextView<'a>),
    Duration(crate::builtins::duration::DurationTextView<'a>),
    CalendarDuration(crate::builtins::datetime::CalendarDurationTextView),
    Struct(StructPreview<'a>),
    StructArray(&'a runmat_value::StructArray),
    ObjectArray(&'a runmat_value::ObjectArray),
    ObjectSummary(&'a Value),
}

impl<'a> FinitePreview<'a> {
    pub(crate) fn from_value(
        value: &'a Value,
        presentation: runmat_value::DisplayPresentation,
        runtime: &'a RuntimeContext,
        authority: &'a CapturedHostAllocation,
    ) -> crate::BuiltinResult<Option<Self>> {
        if let Some(atom) = display_atom(value, presentation) {
            return Ok(Some(Self::Atom(atom)));
        }
        if let Some(grid) = DenseDisplayGrid::from_value(value) {
            return Ok(Some(Self::Dense(grid)));
        }
        if let Value::SparseTensor(value) = value {
            return Ok(Some(Self::Sparse(value)));
        }
        match value {
            Value::Cell(value) => return Ok(CellPreview::new(value).map(Self::Cell)),
            Value::Struct(value) => return Ok(StructPreview::new(value).map(Self::Struct)),
            Value::StructArray(value) => return Ok(Some(Self::StructArray(value))),
            Value::ObjectArray(value) => return Ok(Some(Self::ObjectArray(value))),
            _ => {}
        }
        if let Some(table) =
            crate::builtins::table::ManagedTablePreview::new(value, runtime, authority)?
        {
            return Ok(Some(Self::Table(table)));
        }
        if let Some(dates) =
            crate::builtins::datetime::DatetimeTextView::new_captured(value, runtime, authority)?
        {
            return Ok(Some(Self::Datetime(dates)));
        }
        if let Some(duration) = crate::builtins::duration::DurationTextView::new(value)? {
            return Ok(Some(Self::Duration(duration)));
        }
        if let Some(calendar) = crate::builtins::datetime::CalendarDurationTextView::new(value)? {
            return Ok(Some(Self::CalendarDuration(calendar)));
        }
        if let Value::Object(object) = value {
            use runmat_types::standard::{CALENDAR_DURATION, DATETIME, DURATION};
            // Specialized display must use its own renderer, even when the
            // finite renderer cannot admit that particular layout.
            if !crate::builtins::table::is_table_value(value)
                && !object.is_class(DATETIME)
                && !object.is_class(DURATION)
                && !object.is_class(CALENDAR_DURATION)
            {
                return Ok(Some(Self::ObjectSummary(value)));
            }
        }
        Ok(TextPreview::from_value(value).map(Self::Text))
    }

    pub(crate) fn scratch_columns(&self) -> usize {
        match self {
            Self::Atom(_)
            | Self::Sparse(_)
            | Self::Struct(_)
            | Self::StructArray(_)
            | Self::ObjectArray(_)
            | Self::ObjectSummary(_) => 0,
            Self::Dense(grid) => grid.scratch_columns(),
            Self::Text(text) => text.scratch_columns(),
            Self::Cell(cell) => cell.scratch_columns(),
            Self::Table(table) => table.width(),
            Self::Datetime(dates) => dates.display_scratch_columns(),
            Self::Duration(duration) => duration.display_scratch_columns(),
            Self::CalendarDuration(calendar) => calendar.display_scratch_columns(),
        }
    }

    pub(crate) fn write_console(
        &self,
        out: &mut dyn std::fmt::Write,
        widths: &mut [usize],
        presentation: runmat_value::DisplayPresentation,
    ) -> std::fmt::Result {
        self.write_preview(out, widths, presentation, PreviewEnding::Console)
    }

    pub(super) fn write_capture(
        &self,
        out: &mut dyn std::fmt::Write,
        widths: &mut [usize],
        presentation: runmat_value::DisplayPresentation,
    ) -> std::fmt::Result {
        self.write_preview(out, widths, presentation, PreviewEnding::Capture)
    }

    fn write_preview(
        &self,
        out: &mut dyn std::fmt::Write,
        widths: &mut [usize],
        presentation: runmat_value::DisplayPresentation,
        ending: PreviewEnding,
    ) -> std::fmt::Result {
        match self {
            Self::Atom(atom) => {
                atom.write_top_level(out, presentation.numeric)?;
                out.write_char('\n')
            }
            Self::Dense(grid) => grid.write_preview(out, widths, presentation, ending),
            Self::Sparse(value) => value.write_display(out, presentation.numeric),
            Self::Text(text) => text.write_preview(out, widths, ending),
            Self::Cell(cell) => cell.write_preview(out, widths, presentation, ending),
            Self::Table(table) => {
                with_preview_text(out, ending, |out| table.write(out, widths, presentation))
            }
            Self::Datetime(dates) => with_preview_text(out, ending, |out| {
                dates
                    .write_display(out, widths)
                    .map_err(|_| std::fmt::Error)
            }),
            Self::Duration(duration) => with_preview_text(out, ending, |out| {
                duration
                    .write_display(out, widths)
                    .map_err(|_| std::fmt::Error)
            }),
            Self::CalendarDuration(calendar) => with_preview_text(out, ending, |out| {
                calendar
                    .write_display(out, widths)
                    .map_err(|_| std::fmt::Error)
            }),
            // These Display implementations stream only metadata, without
            // formatting members or invoking user display methods.
            Self::StructArray(value) => writeln!(out, "{value}"),
            Self::ObjectArray(value) => writeln!(out, "{value}"),
            Self::ObjectSummary(value) => writeln!(out, "{value}"),
            Self::Struct(value) => value.write_preview(out, presentation, ending),
        }
    }
}

/// Borrow one complete top-level display line without allocating a line list.
/// Containers and multiline values remain with the full renderer.
pub(super) fn borrowed_capture_line(
    value: &Value,
    presentation: runmat_value::DisplayPresentation,
) -> Option<&str> {
    match value {
        Value::String(runmat_value::StringElement::Text(text)) => single_display_line(text),
        Value::String(runmat_value::StringElement::Missing) => Some(MISSING_STRING_TEXT),
        Value::Bool(value) => Some(presentation.logical(*value)),
        Value::LogicalArray(array)
            if array.data.len() == 1
                && array
                    .shape
                    .iter()
                    .try_fold(1usize, |size, &dim| size.checked_mul(dim))
                    == Some(1) =>
        {
            Some(presentation.logical(array.data[0] != 0))
        }
        _ => None,
    }
}

pub(crate) fn format_for_disp(value: &Value) -> Vec<String> {
    render_value(value, RenderMode::TopLevel)
}

/// The `name =` body of a real, complex or logical array with more than one
/// element, in the disp layout; `None` for scalars, empties and other values.
pub(crate) fn dense_array_display_text(value: &Value) -> Option<String> {
    dense_array_lines(value).map(|lines| lines.join("\n"))
}

fn dense_array_lines(value: &Value) -> Option<Vec<String>> {
    DenseDisplayGrid::from_value(value)?
        .array_display_lines(runmat_value::get_display_presentation())
}

pub(crate) fn format_for_display(value: &Value) -> Vec<String> {
    let rendered = format_for_disp(value);
    if !rendered.is_empty() {
        return rendered;
    }
    let mut line = String::new();
    if write_empty_display(&mut line, value).expect("writing an empty display to a String") {
        vec![line]
    } else {
        rendered
    }
}

/// Write the ordinary display description when the value's layout emits no
/// rows. `disp` intentionally does not use this description.
fn write_empty_display(
    out: &mut dyn std::fmt::Write,
    value: &Value,
) -> Result<bool, std::fmt::Error> {
    match value {
        Value::Tensor(tensor) => {
            let shape = tensor.shape();
            let dtype = tensor.numeric_dtype();
            if dtype == runmat_value::NumericDType::F64 && shape == [0, 0] {
                out.write_str("[]")?;
            } else {
                write_dimensions_separated(out, shape, '×')?;
                let noun = if shape.len() <= 2 { "matrix" } else { "array" };
                write!(out, " empty {} {noun}", dtype.class_name())?;
            }
        }
        Value::ComplexTensor(_) | Value::LogicalArray(_) => out.write_str("[]")?,
        Value::CharArray(array) => {
            write_dimensions_separated(out, array.shape(), '×')?;
            out.write_str(" empty char array")?;
        }
        Value::StringArray(array) => {
            write_dimensions(out, &array.shape)?;
            out.write_str(" empty string array")?;
        }
        Value::Cell(cell) => {
            write_dimensions(out, &cell.shape)?;
            out.write_str(" empty cell array")?;
        }
        _ => return Ok(false),
    }
    Ok(true)
}

pub(super) fn render_value(value: &Value, mode: RenderMode) -> Vec<String> {
    if matches!(mode, RenderMode::TopLevel) {
        let presentation = get_display_presentation();
        if let Some(atom) = display_atom(value, presentation) {
            let mut line = String::new();
            atom.write_top_level(&mut line, presentation.numeric)
                .expect("writing to a String");
            return vec![line];
        }
        if let Some(grid) = DenseDisplayGrid::from_value(value) {
            return grid.lines(presentation);
        }
    }
    match value {
        Value::Object(_) if crate::builtins::table::is_table_value(value) => match mode {
            RenderMode::TopLevel => crate::builtins::table::table_display_text(value)
                .unwrap_or_else(|_| value.to_string())
                .lines()
                .map(|line| line.to_string())
                .collect(),
            RenderMode::Nested => vec![crate::builtins::table::table_summary_text(value)
                .unwrap_or_else(|_| value.to_string())],
        },
        Value::Object(_) if crate::builtins::table::is_categorical_operand(value) => match mode {
            RenderMode::TopLevel => crate::builtins::table::categorical_display_text(value)
                .ok()
                .flatten()
                .unwrap_or_else(|| value.to_string())
                .lines()
                .map(|line| line.to_string())
                .collect(),
            RenderMode::Nested => vec![crate::builtins::table::categorical_summary(value)
                .ok()
                .flatten()
                .unwrap_or_else(|| value.to_string())],
        },
        Value::Object(obj) if obj.is_class(runmat_types::standard::DATETIME) => match mode {
            RenderMode::TopLevel => crate::builtins::datetime::datetime_display_text(value)
                .map(|text| text.unwrap_or_else(|| value.to_string()))
                .unwrap_or_else(|_| value.to_string())
                .lines()
                .map(|line| line.to_string())
                .collect(),
            RenderMode::Nested => vec![crate::builtins::datetime::datetime_summary(value)
                .ok()
                .flatten()
                .unwrap_or_else(|| value.to_string())],
        },
        Value::Object(obj) if obj.is_class(runmat_types::standard::DURATION) => match mode {
            RenderMode::TopLevel => crate::builtins::duration::duration_display_text(value)
                .map(|text| text.unwrap_or_else(|| value.to_string()))
                .unwrap_or_else(|_| value.to_string())
                .lines()
                .map(|line| line.to_string())
                .collect(),
            RenderMode::Nested => vec![crate::builtins::duration::duration_summary(value)
                .ok()
                .flatten()
                .unwrap_or_else(|| value.to_string())],
        },
        Value::Object(obj) if obj.is_class(runmat_types::standard::CALENDAR_DURATION) => match mode
        {
            RenderMode::TopLevel => {
                crate::builtins::datetime::calendar_duration_display_text(value)
                    .map(|text| text.unwrap_or_else(|| value.to_string()))
                    .unwrap_or_else(|_| value.to_string())
                    .lines()
                    .map(|line| line.to_string())
                    .collect()
            }
            RenderMode::Nested => vec![crate::builtins::datetime::calendar_duration_summary(value)
                .ok()
                .flatten()
                .unwrap_or_else(|| value.to_string())],
        },
        Value::String(runmat_value::StringElement::Missing) => vec![MISSING_STRING_TEXT.to_owned()],
        Value::String(runmat_value::StringElement::Text(text)) => match mode {
            RenderMode::TopLevel => split_lines(text),
            RenderMode::Nested => vec![quote_double(text)],
        },
        Value::Symbolic(expr) => vec![expr.to_string()],
        Value::SymbolicArray(array) => match mode {
            RenderMode::TopLevel => array.to_string().lines().map(ToString::to_string).collect(),
            RenderMode::Nested => vec![format!(
                "[{} sym]",
                dims_to_string(&canonical_dims(&array.shape))
            )],
        },
        Value::CharArray(array) => format_char_array(array, mode),
        Value::StringArray(array) => format_string_array(array, mode),
        Value::Num(n) => vec![format_scalar_number(*n)],
        Value::Int(i) => vec![format_int(i)],
        Value::Bool(flag) => vec![get_display_presentation().logical(*flag).to_owned()],
        Value::Tensor(tensor) => match mode {
            RenderMode::TopLevel => {
                dense_array_lines(value).unwrap_or_else(|| split_lines(&tensor.to_string()))
            }
            RenderMode::Nested => format_numeric_tensor_nested(tensor),
        },
        Value::SparseTensor(sparse) => match mode {
            RenderMode::TopLevel => sparse
                .to_string()
                .lines()
                .map(|line| line.to_string())
                .collect(),
            RenderMode::Nested => {
                let nnz = sparse.nnz();
                vec![format!(
                    "<sparse {}×{} {} nnz={}>",
                    sparse.rows,
                    sparse.cols,
                    sparse.class_name(),
                    nnz
                )]
            }
        },
        Value::Complex(re, im) => vec![format!("{}", Value::Complex(*re, *im))],
        Value::ComplexTensor(tensor) => match mode {
            RenderMode::TopLevel => {
                dense_array_lines(value).unwrap_or_else(|| split_lines(&tensor.to_string()))
            }
            RenderMode::Nested => format_complex_tensor_nested(tensor),
        },
        Value::LogicalArray(logical) => match mode {
            RenderMode::TopLevel => {
                dense_array_lines(value).unwrap_or_else(|| split_lines(&logical.to_string()))
            }
            RenderMode::Nested => format_logical_array_nested(logical),
        },
        Value::Struct(struct_value) => match mode {
            RenderMode::TopLevel => format_struct(struct_value),
            RenderMode::Nested => vec!["[1×1 struct]".to_string()],
        },
        Value::StructArray(array) => vec![array.to_string()],
        Value::Cell(cell) => match mode {
            RenderMode::TopLevel => format_cell(cell),
            RenderMode::Nested => {
                let mut line = String::new();
                write_nested_cell_summary(&mut line, &cell.shape)
                    .expect("writing a cell summary to a String");
                vec![line]
            }
        },
        // A nested object member shows its size and full class name in
        // brackets, as the documented display does: `Child: [1×1 pkg.Inner]`.
        Value::Object(object) if matches!(mode, RenderMode::Nested) => {
            vec![format!("[1×1 {}]", object.class_name().display_name())]
        }
        Value::ObjectArray(array) if matches!(mode, RenderMode::Nested) => {
            let mut line = String::from("[");
            write_dimensions_separated(&mut line, array.shape(), '×')
                .expect("writing dimensions to a String");
            line.push(' ');
            line.push_str(array.class_name().display_name());
            line.push(']');
            vec![line]
        }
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
        | Value::OutputList(_) => {
            vec![value.to_string()]
        }
        Value::GpuTensor(_) => vec!["gpuArray".to_string()],
    }
}

mod numeric;
use numeric::*;
mod numeric_grid;
use numeric_grid::DenseDisplayGrid;

mod containers;
pub(crate) use containers::write_string_element as write_display_string_element;
use containers::*;
pub(crate) use containers::{compact_lines, statement_strings};

/// Render one `name: value` member with the ordinary nested renderer. Owners
/// that compose their own object display (settings receivers) pass a name
/// already padded to their column width.
pub(crate) fn format_member_lines(name: &str, value: &Value) -> Vec<String> {
    let mut lines = Vec::new();
    append_member_lines(&mut lines, name, value);
    lines
}
mod left_grid;
use left_grid::LeftGrid;

pub(crate) mod objects;
pub(crate) use objects::default_object_display_lines;
#[cfg(all(test, not(target_arch = "wasm32")))]
pub(crate) use objects::details_binding;

mod utility;
use utility::*;
