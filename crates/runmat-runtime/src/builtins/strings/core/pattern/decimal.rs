//! One decimal run between two literal strings. Whole-text matching uses no regex.

use std::fmt::Write;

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
