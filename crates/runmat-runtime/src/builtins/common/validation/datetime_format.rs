//! One narrow MATLAB datetime input-format translation used by datetime and
//! tabular variable import. Unsupported patterns fail at their caller boundary.

use chrono::{NaiveDate, NaiveDateTime, NaiveTime};
use std::fmt::{self, Write};

pub(crate) fn datetime_format_to_strftime(format: &str) -> String {
    let mut out = String::new();
    write_datetime_format_to_strftime(&mut out, format).expect("writing to a String");
    out
}

pub(crate) fn write_datetime_format_to_strftime(out: &mut dyn Write, format: &str) -> fmt::Result {
    const TOKENS: &[Replacement] = &[
        ('y', 4, "%Y"),
        ('M', 4, "%B"),
        ('M', 3, "%b"),
        ('E', 4, "%A"),
        ('E', 3, "%a"),
        ('M', 2, "%m"),
        ('d', 2, "%d"),
        ('H', 2, "%H"),
        ('m', 2, "%M"),
        ('s', 2, "%S"),
    ];
    replace_in_order(out, TOKENS, format)
}

type Replacement = (char, usize, &'static str);

// Preserve the ordered replacements: the output of one rule can join the
// following input to form a later token (for example, MMm -> %mm -> %%M).
fn replace_in_order(out: &mut dyn Write, rules: &[Replacement], format: &str) -> fmt::Result {
    let Some((&(character, count, replacement), previous)) = rules.split_last() else {
        return out.write_str(format);
    };
    let mut stage = ReplaceRun {
        out,
        character,
        count,
        replacement,
        pending: 0,
    };
    replace_in_order(&mut stage, previous, format)?;
    stage.flush_pending()
}

struct ReplaceRun<'a> {
    out: &'a mut dyn Write,
    character: char,
    count: usize,
    replacement: &'static str,
    pending: usize,
}

impl ReplaceRun<'_> {
    fn flush_pending(&mut self) -> fmt::Result {
        for _ in 0..std::mem::take(&mut self.pending) {
            self.out.write_char(self.character)?;
        }
        Ok(())
    }
}

impl Write for ReplaceRun<'_> {
    fn write_str(&mut self, text: &str) -> fmt::Result {
        for character in text.chars() {
            if character == self.character {
                self.pending += 1;
                if self.pending == self.count {
                    self.pending = 0;
                    self.out.write_str(self.replacement)?;
                }
            } else {
                self.flush_pending()?;
                self.out.write_char(character)?;
            }
        }
        Ok(())
    }
}

pub(crate) fn supported_datetime_input_format(format: &str) -> bool {
    let mut rest = format;
    let mut year = false;
    let mut month = false;
    let mut day = false;
    while !rest.is_empty() {
        if let Some(token) = ["yyyy", "MMM", "MM", "dd", "HH", "mm", "ss"]
            .into_iter()
            .find(|token| rest.starts_with(token))
        {
            year |= token == "yyyy";
            month |= matches!(token, "MMM" | "MM");
            day |= token == "dd";
            rest = &rest[token.len()..];
        } else {
            let Some(ch) = rest.chars().next() else { break };
            if !matches!(ch, '-' | '/' | '.' | ':' | ' ' | ',') {
                return false;
            }
            rest = &rest[ch.len_utf8()..];
        }
    }
    year && month && day
}

pub(crate) fn parse_datetime_with_input_format(
    text: &str,
    format: &str,
) -> Option<(NaiveDateTime, bool)> {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return None;
    }
    let chrono_format = datetime_format_to_strftime(format);
    if let Ok(value) = NaiveDateTime::parse_from_str(trimmed, &chrono_format) {
        return Some((value, true));
    }
    NaiveDate::parse_from_str(trimmed, &chrono_format)
        .ok()
        .map(|date| (date.and_time(NaiveTime::MIN), false))
}
