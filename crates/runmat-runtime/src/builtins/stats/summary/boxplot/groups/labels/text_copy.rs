//! Bounded, fallible copying of user-visible grouping text.

use super::super::super::{allocation_failure, BOXPLOT_ERROR_INVALID_ARGUMENT, NAME};
use runmat_value::{CharArray, Utf16DecodeError};

const COPY_QUANTUM_BYTES: usize = 256;

#[derive(Clone, Copy)]
enum TextSource<'a> {
    Utf8(&'a str),
    CharacterRow { array: &'a CharArray, row: usize },
}

pub(super) enum TextCopyProgress {
    Work(u64),
    Complete(Option<String>),
}

pub(super) struct TextCopy<'a> {
    source: TextSource<'a>,
    cursor: usize,
    output: String,
    last_non_space_end: usize,
}

impl<'a> TextCopy<'a> {
    pub(super) fn utf8(text: &'a str) -> Self {
        Self::new(TextSource::Utf8(text))
    }

    pub(super) fn character_row(array: &'a CharArray, row: usize) -> Self {
        Self::new(TextSource::CharacterRow { array, row })
    }

    fn new(source: TextSource<'a>) -> Self {
        Self {
            source,
            cursor: 0,
            output: String::new(),
            last_non_space_end: 0,
        }
    }

    pub(super) fn step(&mut self) -> crate::BuiltinResult<TextCopyProgress> {
        let mut copied = 0usize;
        while copied < COPY_QUANTUM_BYTES {
            let Some(character) = self.next_character()? else {
                if matches!(&self.source, TextSource::CharacterRow { array, .. } if array.rows > 1)
                {
                    self.output.truncate(self.last_non_space_end);
                }
                let text = std::mem::take(&mut self.output);
                // Typed absence is handled before text copying. Empty strings
                // and blank character rows are omitted by boxplot's grouping
                // contract; present spellings never encode missingness.
                let present = match self.source {
                    TextSource::Utf8(_) => !text.is_empty(),
                    TextSource::CharacterRow { .. } => self.last_non_space_end != 0,
                };
                return Ok(TextCopyProgress::Complete(present.then_some(text)));
            };
            let bytes = character.len_utf8();
            if self.output.capacity() - self.output.len() < bytes {
                self.output.try_reserve(bytes).map_err(|error| {
                    allocation_failure("boxplot: grouping label exceeds available memory", error)
                })?;
            }
            self.output.push(character);
            if !character.is_whitespace() {
                self.last_non_space_end = self.output.len();
            }
            copied += bytes;
        }
        Ok(TextCopyProgress::Work(copied as u64))
    }

    fn next_character(&mut self) -> crate::BuiltinResult<Option<char>> {
        match self.source {
            TextSource::Utf8(text) => {
                let Some(character) = text.get(self.cursor..).and_then(|tail| tail.chars().next())
                else {
                    return Ok(None);
                };
                self.cursor += character.len_utf8();
                Ok(Some(character))
            }
            TextSource::CharacterRow { array, row } => {
                let Some(first) = row_unit(array, row, self.cursor) else {
                    return Ok(None);
                };
                let index = self.cursor;
                let raw = first.raw();
                self.cursor += 1;
                let scalar = match raw {
                    0xD800..=0xDBFF => {
                        let Some(second) = row_unit(array, row, self.cursor) else {
                            return Err(invalid_utf16(index, raw));
                        };
                        let low = second.raw();
                        if !(0xDC00..=0xDFFF).contains(&low) {
                            return Err(invalid_utf16(index, raw));
                        }
                        self.cursor += 1;
                        0x1_0000 + (((raw - 0xD800) as u32) << 10) + (low - 0xDC00) as u32
                    }
                    0xDC00..=0xDFFF => return Err(invalid_utf16(index, raw)),
                    _ => raw as u32,
                };
                Ok(char::from_u32(scalar))
            }
        }
    }
}

fn row_unit(array: &CharArray, row: usize, column: usize) -> Option<runmat_value::Utf16CodeUnit> {
    if array.rows <= 1 {
        array.data().get(column).copied()
    } else {
        let offset = row.checked_mul(array.cols)?.checked_add(column)?;
        (column < array.cols)
            .then(|| array.data().get(offset).copied())
            .flatten()
    }
}

fn invalid_utf16(index: usize, unpaired_surrogate: u16) -> crate::RuntimeError {
    let source = Utf16DecodeError {
        index,
        unpaired_surrogate,
    };
    let mut builder =
        crate::build_runtime_error(format!("boxplot: invalid grouping label text: {source}"))
            .with_builtin(NAME)
            .with_source(source);
    if let Some(identifier) = BOXPLOT_ERROR_INVALID_ARGUMENT.identifier {
        builder = builder.with_identifier(identifier);
    }
    builder.build()
}

#[cfg(test)]
mod tests;
