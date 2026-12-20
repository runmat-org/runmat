//! The dense numeric command-window layout, shared by ordinary and admitted sinks.

use super::*;
use runmat_value::DisplayPresentation;
use runmat_value::NumericScalar;
use std::fmt::{self, Write};

#[derive(Clone, Copy)]
enum Elements<'a> {
    Real(&'a Tensor),
    Complex(&'a ComplexTensor),
    Logical(&'a LogicalArray),
}

pub(crate) struct DenseDisplayGrid<'a> {
    elements: Elements<'a>,
    shape: &'a [usize],
    len: usize,
    rows: usize,
    columns: usize,
}

impl<'a> DenseDisplayGrid<'a> {
    pub(crate) fn from_value(value: &'a Value) -> Option<Self> {
        let (elements, shape, len) = match value {
            Value::Tensor(value) => (
                Elements::Real(value),
                value.shape(),
                tensor::tensor_element_len(value),
            ),
            Value::ComplexTensor(value) => (
                Elements::Complex(value),
                value.shape(),
                tensor::complex_tensor_element_len(value),
            ),
            Value::LogicalArray(value) => {
                (Elements::Logical(value), &value.shape[..], value.data.len())
            }
            _ => return None,
        };
        if len != 0
            && shape
                .iter()
                .try_fold(1usize, |product, axis| product.checked_mul(*axis))
                != Some(len)
        {
            return None;
        }
        let (rows, columns) = match shape {
            [] => (1, 1),
            [columns] => (1, *columns),
            [rows, columns, ..] => (*rows, *columns),
        };
        Some(Self {
            elements,
            shape,
            len,
            rows,
            columns,
        })
    }

    fn scalar(&self) -> bool {
        self.len == 1 && (self.shape.len() <= 2 || matches!(self.elements, Elements::Logical(_)))
    }

    pub(crate) fn scratch_columns(&self) -> usize {
        if self.len == 0 || self.scalar() {
            0
        } else {
            self.columns
        }
    }

    pub(super) fn lines(&self, presentation: DisplayPresentation) -> Vec<String> {
        let mut output = Lines::default();
        self.write(
            &mut output,
            &mut vec![0; self.scratch_columns()],
            presentation,
        )
        .expect("writing an authoritative dense array to its display lines");
        debug_assert!(output.current.is_empty());
        output.lines
    }

    /// The `name =` body of an array with more than one element, laid out as
    /// disp lays it out (`y = [1 2 3]` shows `     1     2     3`). N-D arrays
    /// show `(:,:,k) =` page headers, which the console labels `y(:,:,k) =`.
    pub(super) fn array_display_lines(
        &self,
        presentation: DisplayPresentation,
    ) -> Option<Vec<String>> {
        if self.len <= 1 || self.scalar() {
            return None;
        }
        Some(self.lines(presentation))
    }

    pub(super) fn write_preview(
        &self,
        out: &mut dyn fmt::Write,
        widths: &mut [usize],
        presentation: DisplayPresentation,
        ending: PreviewEnding,
    ) -> fmt::Result {
        with_preview_lines(out, ending, |out| self.write(out, widths, presentation))
    }

    fn write(
        &self,
        out: &mut dyn fmt::Write,
        widths: &mut [usize],
        presentation: DisplayPresentation,
    ) -> fmt::Result {
        if self.len == 0 {
            return Ok(());
        }
        let float_layout = self.float_layout(presentation.numeric);
        if self.scalar() {
            if let Some(layout) = float_layout {
                layout.write_padded(out, self.real_at(0)?, presentation.numeric)?;
            } else {
                self.write_element(out, 0, presentation)?;
            }
            return out.write_char('\n');
        }
        if widths.len() != self.columns {
            return Err(fmt::Error);
        }
        let page_length = self.rows.checked_mul(self.columns).ok_or(fmt::Error)?;
        let mut element = NumericCell::new();
        let integer_width = self.integer_width(presentation)?;
        for (page, start) in (0..self.len).step_by(page_length).enumerate() {
            if self.shape.len() > 2 {
                if page != 0 {
                    out.write_char('\n')?;
                }
                write_page_header(out, page, &self.shape[2..])?;
                if presentation.spacing == DisplaySpacing::Loose {
                    out.write_char('\n')?;
                }
            }
            if let Some(layout) = float_layout {
                for row in 0..self.rows {
                    for column in 0..self.columns {
                        let value = self.real_at(start + column * self.rows + row)?;
                        layout.write_padded(out, value, presentation.numeric)?;
                    }
                    out.write_char('\n')?;
                }
                continue;
            }
            if let Some(width) = integer_width {
                for row in 0..self.rows {
                    for column in 0..self.columns {
                        element.clear();
                        self.write_element(
                            &mut element,
                            start + column * self.rows + row,
                            presentation,
                        )?;
                        let text = element.as_str().trim();
                        write_spaces(out, INTEGER_GAP + width.saturating_sub(text.len()))?;
                        out.write_str(text)?;
                    }
                    out.write_char('\n')?;
                }
                continue;
            }
            for (column, width) in widths.iter_mut().enumerate() {
                *width = NUMERIC_MIN_COLUMN_WIDTH;
                for row in 0..self.rows {
                    element.clear();
                    self.write_element(
                        &mut element,
                        start + column * self.rows + row,
                        presentation,
                    )?;
                    *width = (*width).max(element.len);
                }
            }
            for row in 0..self.rows {
                let mut padding = 0usize;
                for (column, width) in widths.iter().copied().enumerate() {
                    if column != 0 {
                        padding = padding.checked_add(2).ok_or(fmt::Error)?;
                    }
                    element.clear();
                    self.write_element(
                        &mut element,
                        start + column * self.rows + row,
                        presentation,
                    )?;
                    let text = element.as_str();
                    let body = text.trim_start();
                    let leading = width - body.len();
                    padding = padding.checked_add(leading).ok_or(fmt::Error)?;
                    if !body.is_empty() {
                        let trimmed = body.trim_end();
                        write_spaces(out, padding)?;
                        out.write_str(trimmed)?;
                        padding = body.len() - trimmed.len();
                    }
                }
                // The ordinary renderer trims the trailing alignment and cell whitespace.
                out.write_char('\n')?;
            }
        }
        Ok(())
    }

    /// Integer-class and logical arrays share one field across the array: the
    /// widest element, after three spaces (MATLAB shows `int8([-5.5 5.5])` as
    /// `   -6    6` and `[true false true]` as `   1   0   1`).
    fn integer_width(
        &self,
        presentation: DisplayPresentation,
    ) -> Result<Option<usize>, fmt::Error> {
        let uniform = match self.elements {
            Elements::Real(tensor) => tensor.integer_storage().is_some(),
            Elements::Logical(_) => true,
            Elements::Complex(_) => false,
        };
        if !uniform {
            return Ok(None);
        }
        let mut element = NumericCell::new();
        let mut width = 0usize;
        for index in 0..self.len {
            element.clear();
            self.write_element(&mut element, index, presentation)?;
            width = width.max(element.as_str().trim().len());
        }
        Ok(Some(width))
    }

    fn real_at(&self, index: usize) -> Result<NumericScalar, fmt::Error> {
        match self.elements {
            Elements::Real(value) => value.numeric_value_at(index).ok_or(fmt::Error),
            _ => Err(fmt::Error),
        }
    }

    /// The command-window layout of a double or single array in the short and
    /// long formats; `None` for integer classes, logical, complex and the
    /// other numeric formats.
    fn float_layout(&self, mode: FormatMode) -> Option<FloatLayout> {
        let Elements::Real(tensor) = self.elements else {
            return None;
        };
        if tensor.integer_storage().is_some() || self.len == 0 {
            return None;
        }
        FloatLayout::measure(
            (0..self.len).filter_map(|index| tensor.numeric_value_at(index)),
            mode,
        )
    }

    fn write_element(
        &self,
        out: &mut dyn fmt::Write,
        index: usize,
        presentation: DisplayPresentation,
    ) -> fmt::Result {
        match self.elements {
            Elements::Real(value) => {
                let element = value.numeric_value_at(index).ok_or(fmt::Error)?;
                match element.into_int_value() {
                    Some(integer) => write_int(out, &integer, presentation.numeric),
                    None => match element {
                        NumericScalar::F32(single) => {
                            runmat_value::write_single_number(out, single, presentation.numeric)
                        }
                        other => runmat_value::write_number(
                            out,
                            other.materialize_f64(),
                            presentation.numeric,
                        ),
                    },
                }
            }
            Elements::Complex(value) => value.write_element(out, index, presentation.numeric),
            Elements::Logical(value) => out.write_str(presentation.logical(value.data[index] != 0)),
        }
    }
}

fn write_page_header(out: &mut dyn fmt::Write, mut page: usize, axes: &[usize]) -> fmt::Result {
    // MATLAB names each page by its trailing subscripts: `(:,:,2) =` for a
    // 3-D array and `(:,:,1,2) =` for 4-D and higher.
    out.write_str("(:,:")?;
    for size in axes {
        write!(out, ",{}", page % size + 1)?;
        page /= size;
    }
    out.write_str(") =\n")
}

// The longest element is a complex Bank rendering: two signed f64 values,
// each at most 309 integer digits and two decimal places, plus +/− and i.
/// Spaces before each integer-class or logical element.
const INTEGER_GAP: usize = 3;

struct NumericCell {
    bytes: [u8; 640],
    len: usize,
}

impl NumericCell {
    fn new() -> Self {
        Self {
            bytes: [0; 640],
            len: 0,
        }
    }

    fn clear(&mut self) {
        self.len = 0;
    }

    fn as_str(&self) -> &str {
        std::str::from_utf8(&self.bytes[..self.len]).expect("whole UTF-8 writes")
    }
}

impl Write for NumericCell {
    fn write_str(&mut self, text: &str) -> fmt::Result {
        let end = self.len.checked_add(text.len()).ok_or(fmt::Error)?;
        self.bytes
            .get_mut(self.len..end)
            .ok_or(fmt::Error)?
            .copy_from_slice(text.as_bytes());
        self.len = end;
        Ok(())
    }
}

#[derive(Default)]
struct Lines {
    lines: Vec<String>,
    current: String,
}

impl Write for Lines {
    fn write_str(&mut self, text: &str) -> fmt::Result {
        for part in text.split_inclusive('\n') {
            if let Some(line) = part.strip_suffix('\n') {
                self.current.push_str(line);
                self.lines.push(std::mem::take(&mut self.current));
            } else {
                self.current.push_str(part);
            }
        }
        Ok(())
    }
}

/// MATLAB's command-window grid for double and single arrays: every element
/// is right-aligned in one field width (formattedDisplayText.html shows
/// `     1     0     0`). Whole numbers use a 6-character field while every
/// magnitude has at most three digits and a 12-character field up to nine
/// digits. Arrays holding fractions show every element with the format's
/// decimals (`    1.5000    3.0000` in short, three spaces before a long
/// value) while the fixed-point form fits; otherwise each element keeps its
/// own form after a three-space gap. A scalar uses the same field.
#[derive(Clone, Copy)]
pub(super) struct FloatLayout {
    kind: FloatLayoutKind,
    width: usize,
}

#[derive(Clone, Copy, PartialEq)]
enum FloatLayoutKind {
    Whole,
    Fixed(usize),
    Free,
}

impl FloatLayout {
    pub(super) fn measure(
        values: impl Iterator<Item = NumericScalar> + Clone,
        mode: FormatMode,
    ) -> Option<Self> {
        if !matches!(mode, FormatMode::Short | FormatMode::Long) {
            return None;
        }
        let mut whole = true;
        let mut single = false;
        let mut max_abs = 0.0f64;
        for value in values.clone() {
            single |= matches!(value, NumericScalar::F32(_));
            let number = value.materialize_f64();
            if number.is_finite() {
                whole &= number.fract() == 0.0;
                max_abs = max_abs.max(number.abs());
            }
        }
        let kind = if whole && max_abs < 1e9 {
            FloatLayoutKind::Whole
        } else {
            let (limit, decimals) = match mode {
                FormatMode::Short => (1000.0, 4),
                _ if single => (10.0, 7),
                _ => (10.0, 15),
            };
            if !whole && max_abs < limit && max_abs >= if decimals == 4 { 0.01 } else { 0.001 } {
                FloatLayoutKind::Fixed(decimals)
            } else {
                FloatLayoutKind::Free
            }
        };
        let mut layout = Self { kind, width: 0 };
        let mut cell = NumericCell::new();
        let mut longest = 0usize;
        for value in values {
            cell.clear();
            layout.write_text(&mut cell, value, mode).ok()?;
            longest = longest.max(cell.as_str().trim_start_matches('-').len());
        }
        layout.width = match kind {
            FloatLayoutKind::Whole if longest <= 3 => 6,
            FloatLayoutKind::Whole if longest <= 9 => 12,
            FloatLayoutKind::Fixed(_) if mode == FormatMode::Short => longest + 4,
            _ => longest + 3,
        };
        Some(layout)
    }

    fn write_text(
        &self,
        out: &mut dyn fmt::Write,
        value: NumericScalar,
        mode: FormatMode,
    ) -> fmt::Result {
        let number = value.materialize_f64();
        match (self.kind, value) {
            (FloatLayoutKind::Fixed(decimals), _) if number.is_finite() => {
                let number = if number == 0.0 { 0.0 } else { number };
                write!(out, "{number:.decimals$}")
            }
            (_, NumericScalar::F32(single)) => runmat_value::write_single_number(out, single, mode),
            _ => runmat_value::write_number(out, number, mode),
        }
    }

    pub(super) fn write_padded(
        &self,
        out: &mut dyn fmt::Write,
        value: NumericScalar,
        mode: FormatMode,
    ) -> fmt::Result {
        let mut cell = NumericCell::new();
        self.write_text(&mut cell, value, mode)?;
        let text = cell.as_str();
        write_spaces(out, self.width.saturating_sub(text.len()))?;
        out.write_str(text)
    }
}
