//! Shared left-aligned layout for quoted text and cell summaries.

use super::write_spaces;
use std::fmt::{self, Write};

pub(super) struct LeftGrid {
    pub rows: usize,
    pub columns: usize,
    pub indent: usize,
    /// Spaces between columns.
    pub gap: usize,
}

pub(super) type CellWriter<'a> = dyn Fn(&mut dyn Write, usize, usize) -> fmt::Result + 'a;

impl LeftGrid {
    pub(super) fn prepare(&self, widths: &mut [usize], render: &CellWriter<'_>) -> fmt::Result {
        if widths.len() != self.columns {
            return Err(fmt::Error);
        }
        for (column, width) in widths.iter_mut().enumerate() {
            *width = 1;
            for row in 0..self.rows {
                *width = (*width).max(measure(render, row, column)?.characters);
            }
        }
        Ok(())
    }

    pub(super) fn write_row(
        &self,
        out: &mut dyn Write,
        row: usize,
        widths: &[usize],
        render: &CellWriter<'_>,
    ) -> fmt::Result {
        // Keep all real whitespace inside the row; trim only the suffix after
        // the final non-whitespace character, as in the ordinary renderer.
        let mut last = None;
        for column in (0..self.columns).rev() {
            let width = measure(render, row, column)?;
            if width.trimmed != 0 {
                last = Some((column, width.trimmed));
                break;
            }
        }
        let Some((last, trimmed)) = last else {
            return Ok(());
        };
        write_spaces(out, self.indent)?;
        for (column, width) in widths[..last].iter().copied().enumerate() {
            let characters = measure(render, row, column)?.characters;
            render(out, row, column)?;
            write_spaces(out, width.checked_sub(characters).ok_or(fmt::Error)?)?;
            write_spaces(out, self.gap)?;
        }
        render(
            &mut Prefix {
                out,
                remaining: trimmed,
            },
            row,
            last,
        )
    }

    pub(super) fn lines(&self, render: &CellWriter<'_>) -> Vec<String> {
        let mut widths = vec![0; self.columns];
        self.prepare(&mut widths, render)
            .expect("valid display grid");
        (0..self.rows)
            .map(|row| {
                let mut text = String::new();
                self.write_row(&mut text, row, &widths, render)
                    .expect("writing to a String");
                text
            })
            .collect()
    }
}

#[derive(Default)]
struct Width {
    characters: usize,
    trimmed: usize,
}

impl Write for Width {
    fn write_str(&mut self, text: &str) -> fmt::Result {
        for character in text.chars() {
            self.characters = self.characters.checked_add(1).ok_or(fmt::Error)?;
            if !character.is_whitespace() {
                self.trimmed = self.characters;
            }
        }
        Ok(())
    }
}

fn measure(render: &CellWriter<'_>, row: usize, column: usize) -> Result<Width, fmt::Error> {
    let mut width = Width::default();
    render(&mut width, row, column)?;
    Ok(width)
}

struct Prefix<'a> {
    out: &'a mut dyn Write,
    remaining: usize,
}

impl Write for Prefix<'_> {
    fn write_str(&mut self, text: &str) -> fmt::Result {
        if self.remaining == 0 {
            return Ok(());
        }
        let mut characters = text.char_indices();
        if let Some((limit, _)) = characters.nth(self.remaining) {
            self.remaining = 0;
            return self.out.write_str(&text[..limit]);
        }
        self.remaining -= text.chars().count();
        self.out.write_str(text)
    }
}
