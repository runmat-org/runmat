//! Row-aligned scalar text, with column widths supplied by the caller.

use crate::{BuiltinResult, RuntimeError};
use std::fmt::{self, Write};

pub(crate) struct TextGrid {
    elements: usize,
    rows: usize,
    columns: usize,
}

impl TextGrid {
    pub(crate) fn column_major(shape: &[usize], elements: usize) -> Self {
        let (rows, columns) = match shape {
            [] => (0, 0),
            [columns] => (1, *columns),
            [rows, columns, ..] => (*rows, *columns),
        };
        Self {
            elements,
            rows,
            columns,
        }
    }

    pub(crate) fn scratch_columns(&self) -> usize {
        if self.elements <= 1 {
            0
        } else {
            self.columns
        }
    }

    pub(crate) fn write(
        &self,
        out: &mut dyn Write,
        widths: &mut [usize],
        mut cell: impl FnMut(&mut dyn Write, usize) -> BuiltinResult<()>,
        output_error: impl Fn() -> RuntimeError,
    ) -> BuiltinResult<()> {
        if widths.len() != self.scratch_columns() {
            return Err(output_error());
        }
        if self.elements == 1 {
            return cell(out, 0);
        }
        if self.elements == 0 && self.columns != 0 {
            return Ok(());
        }
        if self
            .rows
            .checked_mul(self.columns)
            .is_none_or(|page| page > self.elements)
        {
            return Err(output_error());
        }
        for (column, width) in widths.iter_mut().enumerate() {
            *width = 0;
            for row in 0..self.rows {
                let mut count = CharacterCount::default();
                cell(&mut count, row + column * self.rows)?;
                *width = (*width).max(count.characters);
            }
        }
        for row in 0..self.rows {
            if row != 0 {
                out.write_char('\n').map_err(|_| output_error())?;
            }
            for (column, width) in widths.iter().copied().enumerate() {
                if column != 0 {
                    out.write_str("  ").map_err(|_| output_error())?;
                }
                let mut count = CharacterCount {
                    output: Some(out),
                    ..Default::default()
                };
                cell(&mut count, row + column * self.rows)?;
                let padding = width
                    .checked_sub(count.characters)
                    .ok_or_else(&output_error)?;
                write!(out, "{:padding$}", "").map_err(|_| output_error())?;
            }
        }
        Ok(())
    }
}

#[derive(Default)]
struct CharacterCount<'a> {
    characters: usize,
    output: Option<&'a mut dyn Write>,
}

impl Write for CharacterCount<'_> {
    fn write_str(&mut self, text: &str) -> fmt::Result {
        self.characters = self
            .characters
            .checked_add(text.chars().count())
            .ok_or(fmt::Error)?;
        self.output
            .as_deref_mut()
            .map_or(Ok(()), |out| out.write_str(text))
    }
}
