//! One decimal run between two literal strings. Whole-text matching uses no regex.

use std::fmt::Write;

use crate::builtins::strings::core::classification::is_decimal_digit;

pub(super) const PREFIX: &str = "DecimalPrefix";
pub(super) const SUFFIX: &str = "DecimalSuffix";
pub(super) const MINIMUM: &str = "DecimalMinimum";
pub(super) const MAXIMUM: &str = "DecimalMaximum";

#[derive(Clone, Copy)]
pub(crate) struct DecimalRun<'a> {
    pub(super) prefix: &'a str,
    pub(super) suffix: &'a str,
    pub(super) minimum: u64,
    pub(super) maximum: Option<u64>,
}

impl DecimalRun<'_> {
    pub(crate) fn parts(&self) -> (&str, &str, u64, Option<u64>) {
        (self.prefix, self.suffix, self.minimum, self.maximum)
    }

    pub(super) fn matches_whole<E>(
        self,
        text: &str,
        mut checkpoint: impl FnMut() -> Result<(), E>,
    ) -> Result<bool, E> {
        checkpoint()?;
        let start = self.prefix.len();
        let Some(end) = text.len().checked_sub(self.suffix.len()) else {
            return Ok(false);
        };
        if start > end || ((end - start) as u64) < self.minimum {
            return Ok(false);
        }
        // Chunk the byte comparisons so arbitrary valid variable names cannot
        // hide an uninterruptible comparison of a large prefix or suffix.
        for (actual, expected) in [
            (&text.as_bytes()[..start], self.prefix.as_bytes()),
            (&text.as_bytes()[end..], self.suffix.as_bytes()),
        ] {
            for (actual, expected) in actual.chunks(4096).zip(expected.chunks(4096)) {
                checkpoint()?;
                if actual != expected {
                    return Ok(false);
                }
            }
        }
        // The matched literals are UTF-8, so both slicing boundaries are valid.
        let mut count = 0u64;
        for ch in text[start..end].chars() {
            if count.is_multiple_of(256) {
                checkpoint()?;
            }
            if !is_decimal_digit(ch) || self.maximum == Some(count) {
                return Ok(false);
            }
            count += 1;
        }
        Ok(count >= self.minimum)
    }

    pub(super) fn append_regex(self, output: &mut String) {
        output.push_str(&regex::escape(self.prefix));
        self.append_quantifier(output);
        output.push_str(&regex::escape(self.suffix));
    }

    pub(super) fn append_quantifier(self, output: &mut String) {
        match self.maximum {
            Some(maximum) if maximum == self.minimum => {
                write!(output, "\\d{{{maximum}}}").expect("write count to string");
            }
            Some(maximum) => {
                write!(output, "\\d{{{},{maximum}}}", self.minimum).expect("write count to string");
            }
            None if self.minimum == 1 => output.push_str(r"\d+"),
            None => {
                write!(output, "\\d{{{},}}", self.minimum).expect("write count to string");
            }
        }
    }
}
