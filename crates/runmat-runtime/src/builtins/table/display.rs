use super::*;
use crate::builtins::datetime::DatetimeTextView;
use crate::builtins::io::disp::write_display_string_element;
use crate::context::{
    host_allocation::{
        host_allocation_runtime_error, CapturedHostAllocation, HostAllocationError, HostControlVec,
    },
    RuntimeContext,
};
use runmat_value::{get_display_presentation, DisplayPresentation, DisplaySpacing};
use std::fmt::{self, Write};

pub fn table_display_text(value: &Value) -> BuiltinResult<String> {
    let object = table_object(value)
        .ok_or_else(|| invalid_argument("table display expects tabular object"))?;
    let layout = TableLayout::new(
        object,
        ColumnNames::Owned(table_variable_names_from_object(object)?),
    )?;
    let runtime = crate::context::legacy::active();
    let temporal = (0..layout.width())
        .map(|column| {
            layout.value(column).and_then(|value| {
                DatetimeTextView::new(value, runtime.as_ref())
                    .ok()
                    .flatten()
            })
        })
        .collect::<Vec<_>>();
    let mut widths = vec![0; layout.width()];
    let mut text = String::new();
    layout
        .write(
            &mut text,
            &mut widths,
            &temporal,
            get_display_presentation(),
        )
        .map_err(|_| invalid_argument("table display could not render the column layout"))?;
    Ok(text)
}

enum ColumnNames<'a> {
    /// The variable storage, after its keys were checked against the
    /// declared VariableNames in order.
    Declared(&'a StructValue),
    Owned(Vec<String>),
}

struct TableLayout<'a> {
    rows: usize,
    class: runmat_types::StaticClassIdentity,
    names: ColumnNames<'a>,
    variables: Option<&'a StructValue>,
}

/// Borrow canonical metadata and columns. The caller admits the width scratch
/// and output bytes using the same captured workspace as row selection.
pub(crate) struct ManagedTablePreview<'a> {
    layout: TableLayout<'a>,
    temporal: Option<HostControlVec<Option<DatetimeTextView<'a>>>>,
}

impl<'a> ManagedTablePreview<'a> {
    pub(crate) fn new(
        value: &'a Value,
        runtime: &'a RuntimeContext,
        authority: &'a CapturedHostAllocation,
    ) -> BuiltinResult<Option<Self>> {
        let Some(layout) = Self::canonical_layout(value) else {
            return Ok(None);
        };
        let allocation = |cause| {
            host_allocation_runtime_error(
                Some(runtime),
                "RunMat:table:PreviewWorkspace",
                "table display lost its selected preview workspace",
                cause,
            )
        };
        let has_dates = layout.rows != 0
            && (0..layout.width()).any(|column| {
                layout
                    .value(column)
                    .is_some_and(crate::builtins::datetime::is_datetime_object)
            });
        let temporal = if has_dates {
            let owner = authority
                .control_owner()
                .ok_or_else(|| allocation(HostAllocationError::MissingManagedOwner))?;
            let mut dates =
                HostControlVec::with_capacity(layout.width(), Some(&owner)).map_err(allocation)?;
            for column in 0..layout.width() {
                let view = match layout.value(column) {
                    Some(value) => DatetimeTextView::new_captured(value, runtime, authority)?,
                    None => None,
                };
                dates
                    .try_push(view)
                    .map_err(|_| allocation(HostAllocationError::Overflow))?;
            }
            Some(dates)
        } else {
            None
        };
        authority.check(runtime).map_err(allocation)?;
        Ok(Some(Self { layout, temporal }))
    }

    fn canonical_layout(value: &'a Value) -> Option<TableLayout<'a>> {
        let object = table_object(value)?;
        let Value::Struct(props) = super::object::stored_table_properties(object)? else {
            return None;
        };
        let names = super::object::TextList::read(props.fields.get(VARIABLE_NAMES)?)?;
        let variables = table_variables_ref(object).ok()??;
        let layout = TableLayout::new(object, ColumnNames::Declared(variables)).ok()?;
        if names.len() != variables.fields.len()
            || !variables
                .fields
                .keys()
                .enumerate()
                .all(|(index, key)| names.matches(index, key))
            || (layout.rows != 0 && !variables.fields.values().all(can_write_value))
        {
            return None;
        }
        Some(layout)
    }

    pub(crate) fn width(&self) -> usize {
        self.layout.width()
    }

    pub(crate) fn write(
        &self,
        out: &mut dyn Write,
        widths: &mut [usize],
        presentation: DisplayPresentation,
    ) -> fmt::Result {
        self.layout.write(
            out,
            widths,
            self.temporal.as_deref().unwrap_or(&[]),
            presentation,
        )
    }
}

impl<'a> TableLayout<'a> {
    fn new(object: &'a ObjectInstance, names: ColumnNames<'a>) -> BuiltinResult<Self> {
        Ok(Self {
            rows: table_height(object)?,
            class: if object.is_class(TIMETABLE_CLASS) {
                TIMETABLE_CLASS
            } else {
                TABLE_CLASS
            },
            names,
            variables: table_variables_ref(object)?,
        })
    }

    fn width(&self) -> usize {
        match &self.names {
            ColumnNames::Declared(variables) => variables.fields.len(),
            ColumnNames::Owned(names) => names.len(),
        }
    }

    fn name(&self, column: usize) -> Option<&str> {
        match &self.names {
            ColumnNames::Declared(variables) => {
                variables.fields.get_index(column).map(|(key, _)| key)
            }
            ColumnNames::Owned(names) => names.get(column).map(String::as_str),
        }
    }

    fn value(&self, column: usize) -> Option<&'a Value> {
        self.variables?.fields.get(self.name(column)?)
    }

    fn cell(
        &self,
        out: &mut dyn Write,
        temporal: &[Option<DatetimeTextView<'_>>],
        row: usize,
        column: usize,
        presentation: DisplayPresentation,
    ) -> fmt::Result {
        if let Some(value) = self.value(column) {
            let datetime = temporal.get(column).and_then(Option::as_ref);
            write_table_cell(out, value, datetime, row, presentation)?;
        }
        Ok(())
    }

    /// MATLAB's `disp(T)` layout (table.html "Display"; the
    /// formattedDisplayText.html table example): a four-space indent and
    /// four-space gaps, each variable name over an underline as wide as its
    /// column, a blank line under the underline in loose spacing, then the
    /// rows. Each column is the wider of its name and its values. Numbers and
    /// logicals align right within their block of values, text aligns left,
    /// and the name and the block are centered in the column (extra space on
    /// the right). Bold header markup is `<strong>`; `SuppressMarkup` drops it.
    fn write(
        &self,
        out: &mut dyn Write,
        widths: &mut [usize],
        temporal: &[Option<DatetimeTextView<'_>>],
        presentation: DisplayPresentation,
    ) -> fmt::Result {
        if widths.len() != self.width() {
            return Err(fmt::Error);
        }
        if widths.is_empty() {
            return write!(out, "  {}x0 empty {}", self.rows, self.class);
        }
        let presentation = table_cell_presentation(presentation);
        let preview = self.rows.min(12);
        for (column, width) in widths.iter_mut().enumerate() {
            let name = self.name(column).ok_or(fmt::Error)?;
            *width = name.chars().count().max(self.block_width(
                temporal,
                column,
                preview,
                presentation,
            )?);
        }
        for (column, width) in widths.iter().copied().enumerate() {
            let name = self.name(column).ok_or(fmt::Error)?;
            let (left, right) = centered(width, name.chars().count())?;
            out.write_str("    ")?;
            write_padding(out, left)?;
            if presentation.markup {
                out.write_str("<strong>")?;
                write_header_text(out, name)?;
                out.write_str("</strong>")?;
            } else {
                out.write_str(name)?;
            }
            if column + 1 != widths.len() {
                write_padding(out, right)?;
            }
        }
        out.write_char('\n')?;
        for width in widths.iter().copied() {
            out.write_str("    ")?;
            if presentation.markup {
                out.write_str("<strong>")?;
            }
            for _ in 0..width {
                out.write_char('_')?;
            }
            if presentation.markup {
                out.write_str("</strong>")?;
            }
        }
        if presentation.spacing == DisplaySpacing::Loose && preview != 0 {
            out.write_char('\n')?;
        }
        for row in 0..preview {
            out.write_char('\n')?;
            for (column, width) in widths.iter().copied().enumerate() {
                let block = self.block_width(temporal, column, preview, presentation)?;
                let (left, right) = centered(width, block)?;
                let mut length = CellWidth::default();
                self.cell(&mut length, temporal, row, column, presentation)?;
                let cell = length.characters;
                let inner = block.checked_sub(cell).ok_or(fmt::Error)?;
                let (before, after) = if self.right_aligned(column) {
                    (inner, 0)
                } else {
                    (0, inner)
                };
                out.write_str("    ")?;
                write_padding(out, left + before)?;
                self.cell(out, temporal, row, column, presentation)?;
                write_padding(out, after + right)?;
            }
        }
        if preview < self.rows {
            write!(out, "\n\n    ... {} more rows", self.rows - preview)?;
        }
        Ok(())
    }

    /// Width in characters of the widest displayed value in `column`.
    fn block_width(
        &self,
        temporal: &[Option<DatetimeTextView<'_>>],
        column: usize,
        preview: usize,
        presentation: DisplayPresentation,
    ) -> Result<usize, fmt::Error> {
        let mut block = 0usize;
        for row in 0..preview {
            let mut length = CellWidth::default();
            self.cell(&mut length, temporal, row, column, presentation)?;
            block = block.max(length.characters);
        }
        Ok(block)
    }

    fn right_aligned(&self, column: usize) -> bool {
        matches!(
            self.value(column),
            Some(
                Value::Tensor(_)
                    | Value::Num(_)
                    | Value::Int(_)
                    | Value::Complex(..)
                    | Value::ComplexTensor(_)
                    | Value::SparseTensor(_)
            )
        )
    }
}

/// Table variables use the compact numeric styles: `format short` shows each
/// value with up to five significant digits (`868.54`, `5670`), `format long`
/// with up to fifteen; the other styles apply as selected.
fn table_cell_presentation(mut presentation: DisplayPresentation) -> DisplayPresentation {
    presentation.numeric = match presentation.numeric {
        runmat_value::FormatMode::Short => runmat_value::FormatMode::ShortG,
        runmat_value::FormatMode::Long => runmat_value::FormatMode::LongG,
        other => other,
    };
    presentation
}

/// Left and right padding that center `content` characters in `width`, with
/// the odd space on the right.
fn centered(width: usize, content: usize) -> Result<(usize, usize), fmt::Error> {
    let spare = width.checked_sub(content).ok_or(fmt::Error)?;
    Ok((spare / 2, spare - spare / 2))
}

#[derive(Default)]
struct CellWidth {
    characters: usize,
}

impl Write for CellWidth {
    fn write_str(&mut self, text: &str) -> fmt::Result {
        self.characters = self
            .characters
            .checked_add(text.chars().count())
            .ok_or(fmt::Error)?;
        Ok(())
    }
}

fn write_padding(out: &mut dyn Write, width: usize) -> fmt::Result {
    write!(out, "{:width$}", "")
}

fn write_header_text(out: &mut dyn Write, text: &str) -> fmt::Result {
    for character in text.chars() {
        match character {
            '&' => out.write_str("&amp;")?,
            '<' => out.write_str("&lt;")?,
            '>' => out.write_str("&gt;")?,
            value => out.write_char(value)?,
        }
    }
    Ok(())
}

pub fn table_summary_text(value: &Value) -> BuiltinResult<String> {
    let object = match value {
        Value::Object(object) if is_tabular_class(object) => object,
        _ => return Err(invalid_argument("table display expects tabular object")),
    };
    let class_label = if object.is_class(TIMETABLE_CLASS) {
        TIMETABLE_CLASS
    } else {
        TABLE_CLASS
    };
    Ok(format!(
        "{}x{} {}",
        table_height(object)?,
        table_width(object)?,
        class_label
    ))
}

// The fallback writes through Value's ordinary sink. Check any values it
// visits before writing, so a nested cell cannot open an unbounded formatter.
fn can_write_value(value: &Value) -> bool {
    match value {
        Value::Cell(array) if array.shape.len() <= 2 => array.data().iter().all(can_write_value),
        Value::Struct(object) => object.fields.values().all(can_write_value),
        Value::OutputList(values) => values.iter().all(can_write_value),
        Value::Object(_)
        | Value::Cell(_)
        | Value::CharArray(_)
        | Value::Tensor(_)
        | Value::ComplexTensor(_)
        | Value::StructArray(_)
        | Value::SparseTensor(_)
        | Value::StringArray(_)
        | Value::String(_)
        | Value::LogicalArray(_)
        | Value::Bool(_)
        | Value::Num(_)
        | Value::Int(_)
        | Value::Complex(..)
        | Value::ObjectArray(_) => true,
        _ => false,
    }
}

fn write_table_cell(
    out: &mut dyn Write,
    value: &Value,
    datetime: Option<&DatetimeTextView<'_>>,
    row: usize,
    presentation: DisplayPresentation,
) -> fmt::Result {
    match value {
        Value::Tensor(tensor) => match tensor.numeric_value_at(row) {
            Some(scalar) => match scalar.into_int_value() {
                Some(integer) => integer.write_decimal(out),
                None => match scalar {
                    runmat_value::NumericScalar::F32(single) => {
                        runmat_value::write_single_number(out, single, presentation.numeric)
                    }
                    other => runmat_value::write_number(
                        out,
                        other.materialize_f64(),
                        presentation.numeric,
                    ),
                },
            },
            None => Ok(()),
        },
        Value::SparseTensor(tensor) => tensor.write_display(out, presentation.numeric),
        Value::Int(integer) => integer.write_decimal(out),
        Value::Num(number) => runmat_value::write_number(out, *number, presentation.numeric),
        Value::Complex(real, imaginary) => {
            runmat_value::write_complex_number(out, *real, *imaginary, presentation.numeric)
        }
        Value::String(text) => write_display_string_element(out, text),
        Value::StringArray(array) => match array.data().get(row) {
            Some(text) => write_display_string_element(out, text),
            None => Ok(()),
        },
        Value::LogicalArray(array) => match array.data.get(row) {
            Some(value) => out.write_str(presentation.logical(*value != 0)),
            None => Ok(()),
        },
        Value::Bool(value) => out.write_str(presentation.logical(*value)),
        Value::Object(obj) if obj.is_class(runmat_types::standard::DATETIME) => {
            if let Some(view) = datetime.filter(|view| view.is_captured()) {
                return match view.write_prepared_text(out, row).map_err(|_| fmt::Error)? {
                    true => Ok(()),
                    false => write!(out, "{value}"),
                };
            }
            match datetime.and_then(|view| view.text(row).ok().flatten()) {
                Some(text) => out.write_str(&text),
                None => write!(out, "{value}"),
            }
        }
        Value::Object(obj) if obj.is_class(CATEGORICAL_CLASS) => match categorical_text(obj, row) {
            Some(text) => out.write_str(text),
            None => write!(out, "{value}"),
        },
        other => write!(out, "{other}"),
    }
}

pub(crate) fn categorical_label_at(object: &ObjectInstance, row: usize) -> Option<String> {
    categorical_text(object, row).map(ToOwned::to_owned)
}

fn categorical_text(object: &ObjectInstance, row: usize) -> Option<&str> {
    let code = match object.properties().get("Codes")? {
        Value::Tensor(tensor) => tensor.get2(row, 0).ok()?,
        _ => return None,
    };
    if !code.is_finite() || code < 1.0 {
        return Some("<undefined>");
    }
    let idx = code.round() as usize - 1;
    match object.properties().get("Categories")? {
        Value::StringArray(array) => array
            .data()
            .get(idx)
            .map(|text| text.as_str().unwrap_or("<missing>")),
        _ => None,
    }
}

pub(super) fn format_key_number(value: f64) -> String {
    if value.is_nan() {
        "NaN".to_string()
    } else if value.is_infinite() {
        value.to_string()
    } else {
        trim_float(format!("{value:.17}"))
    }
}

pub(super) fn trim_float(mut text: String) -> String {
    if let Some(dot) = text.find('.') {
        let mut end = text.len();
        while end > dot + 1 && text.as_bytes()[end - 1] == b'0' {
            end -= 1;
        }
        if end == dot + 1 {
            end -= 1;
        }
        text.truncate(end);
    }
    text
}

/// Display text of a categorical or nominal array (categorical.html): each
/// element shows its category name, undefined elements show `<undefined>`,
/// and columns are padded to a common width. Returns `None` for other values.
pub fn categorical_display_text(value: &Value) -> BuiltinResult<Option<String>> {
    let Value::Object(object) = value else {
        return Ok(None);
    };
    if !is_categorical_operand(value) {
        return Ok(None);
    }
    let labels = categorical_observation_labels(object)?;
    let shape = categorical_display_shape(object, labels.len());
    if labels.is_empty() {
        return Ok(Some(format!(
            "{} empty {} array",
            shape
                .iter()
                .map(ToString::to_string)
                .collect::<Vec<_>>()
                .join("×"),
            object.class_name()
        )));
    }
    let grid =
        crate::builtins::common::format::text_grid::TextGrid::column_major(&shape, labels.len());
    let mut widths = vec![0; grid.scratch_columns()];
    let mut text = String::new();
    grid.write(
        &mut text,
        &mut widths,
        |out, index| {
            let label = labels.get(index).ok_or_else(|| {
                invalid_variable("categorical: display index is outside the array")
            })?;
            out.write_str(label.as_deref().unwrap_or("<undefined>"))
                .map_err(|_| invalid_variable("categorical: unable to write display text"))
        },
        || invalid_variable("categorical: unable to write display text"),
    )?;
    Ok(Some(text))
}

/// One-line summary of a categorical or nominal array inside a container:
/// the label of a scalar, otherwise `[m×n categorical]`.
pub fn categorical_summary(value: &Value) -> BuiltinResult<Option<String>> {
    let Value::Object(object) = value else {
        return Ok(None);
    };
    if !is_categorical_operand(value) {
        return Ok(None);
    }
    let labels = categorical_observation_labels(object)?;
    if labels.len() == 1 {
        return Ok(Some(
            labels[0]
                .clone()
                .unwrap_or_else(|| "<undefined>".to_owned()),
        ));
    }
    let shape = categorical_display_shape(object, labels.len());
    Ok(Some(format!(
        "[{} {}]",
        shape
            .iter()
            .map(ToString::to_string)
            .collect::<Vec<_>>()
            .join("×"),
        object.class_name()
    )))
}

fn categorical_display_shape(object: &ObjectInstance, len: usize) -> Vec<usize> {
    match object.property("Codes") {
        Some(Value::Tensor(codes)) if codes.shape().len() >= 2 => codes.shape().to_vec(),
        _ => vec![len, usize::from(len > 0)],
    }
}
