//! The dense numeric command-window layout, shared by ordinary and admitted sinks.

use super::*;
use runmat_value::DisplayPresentation;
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

    pub(crate) fn write_console(
        &self,
        out: &mut dyn fmt::Write,
        widths: &mut [usize],
        presentation: DisplayPresentation,
    ) -> fmt::Result {
        let mut console = ConsoleLines {
            out,
            pending_newline: false,
            ends_with_newline: false,
        };
        self.write(&mut console, widths, presentation)?;
        // The ordinary path joins logical lines, then ensures one final
        // newline. A final empty line after another line needs no extra byte.
        if console.pending_newline && !console.ends_with_newline {
            console.out.write_char('\n')?;
        }
        Ok(())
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
        if self.scalar() {
            self.write_element(out, 0, presentation)?;
            return out.write_char('\n');
        }
        if widths.len() != self.columns {
            return Err(fmt::Error);
        }
        let page_length = self.rows.checked_mul(self.columns).ok_or(fmt::Error)?;
        let mut element = NumericCell::new();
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
                    None => runmat_value::write_number(
                        out,
                        element.materialize_f64(),
                        presentation.numeric,
                    ),
                }
            }
            Elements::Complex(value) => value.write_element(out, index, presentation.numeric),
            Elements::Logical(value) => out.write_str(presentation.logical(value.data[index] != 0)),
        }
    }
}

struct ConsoleLines<'a> {
    out: &'a mut dyn fmt::Write,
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

fn write_spaces(out: &mut dyn fmt::Write, mut count: usize) -> fmt::Result {
    const BLOCK: &str = "                                                                ";
    while count >= BLOCK.len() {
        out.write_str(BLOCK)?;
        count -= BLOCK.len();
    }
    out.write_str(&BLOCK[..count])
}

fn write_page_header(out: &mut dyn fmt::Write, mut page: usize, axes: &[usize]) -> fmt::Result {
    if axes.len() == 1 {
        return writeln!(out, "(:,:,{}) =", page + 1);
    }
    out.write_str("(:,:,[")?;
    for (axis, size) in axes.iter().enumerate() {
        if axis != 0 {
            out.write_char(',')?;
        }
        write!(out, "{}", page % size + 1)?;
        page /= size;
    }
    out.write_str("]) =\n")
}

// The longest element is a complex Bank rendering: two signed f64 values,
// each at most 309 integer digits and two decimal places, plus +/− and i.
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
